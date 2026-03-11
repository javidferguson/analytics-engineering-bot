"""
Main LangGraph supervisor graph.

Topology:
  START
    └─> memory_load  (inject long-term memory context + user preferences)
          ├─> planner  (if /plan toggle OR is_complex detected by supervisor)
          │     └─> supervisor
          └─> supervisor  (LLM router → RouterDecision)
                ├─> data_engineering ──┐
                ├─> analytics ─────────┼─> (analytics may chain to reporting)
                ├─> code ──────────────┤
                ├─> reporting ─────────┤
                ├─> skills ────────────┘
                │         all sub-agents → critic
                └─> finish ──────────────────────> memory_save → END

  critic → (passed or max retries) → memory_save → END
         → (retry) → supervisor (with critique feedback injected)
"""
from __future__ import annotations

import asyncio
import os
from functools import lru_cache
from typing import Any

import mlflow
import structlog
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agents.analytics import AnalyticsAgent
from agents.code import CodeAgent
from agents.critic import CriticAgent
from agents.data_engineering import DataEngineeringAgent
from agents.planner import PlannerAgent
from agents.reporting import ReportingAgent
from memory.checkpointer import get_checkpointer
from memory.user_profile import get_user_profile
from memory.vector_store import get_vector_memory
from observability.mlflow_tracker import log_supervisor_run
from skills.agent import SkillsAgent
from supervisor.router import (
    RouterDecision,
    build_router_chain,
    route_after_agent,
    route_after_critic,
)
from supervisor.state import AgentState
from tools.registry import ToolRegistry

log = structlog.get_logger(__name__)


SUPERVISOR_SYSTEM = """You are ONA, an expert data engineering and analytics AI assistant.
You have access to specialized sub-agents for:
- Data engineering tasks (SQL, pipelines, data quality)
- Analytics and insights (querying warehouses, statistical analysis)
- Code (codebase search, file read/edit, grep)
- Reporting (Metabase dashboards, PDF and HTML reports)
- Skills (extended capabilities: dbt, notifications, custom integrations)

Be concise, precise, and always confirm what action you're taking before delegating."""


# ── Per-agent LLM factory ──────────────────────────────────────────────────────

def _get_agent_llm(agent_name: str = "default"):
    """
    Return the configured LLM for a specific agent.
    Resolution order:
      1. {AGENT_NAME}_LLM_PROVIDER / {AGENT_NAME}_LLM_MODEL   (per-agent override)
      2. LLM_PROVIDER / LLM_MODEL                              (global default)
      3. ollama / qwen3:8b                                      (built-in fallback)

    Examples:
      ANALYTICS_LLM_PROVIDER=openai  ANALYTICS_LLM_MODEL=gpt-4o
      PLANNER_LLM_MODEL=qwen3:14b
      LLM_PROVIDER=ollama            LLM_MODEL=qwen3:8b
    """
    prefix = agent_name.upper()
    provider = os.getenv(
        f"{prefix}_LLM_PROVIDER",
        os.getenv("LLM_PROVIDER", "ollama"),
    ).lower()
    model = os.getenv(
        f"{prefix}_LLM_MODEL",
        os.getenv("LLM_MODEL", "qwen3:8b"),
    )

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            base_url=os.getenv("OLLAMA_HOST", "http://ollama:11434"),
            num_ctx=int(os.getenv("OLLAMA_CONTEXT_LIMIT", "4096")),
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0)

    # openai (default cloud fallback)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=0, streaming=True)


# ── Supervisor graph ───────────────────────────────────────────────────────────

class SupervisorGraph:
    """Encapsulates the full LangGraph workflow."""

    def __init__(self, checkpointer: AsyncPostgresSaver):
        # Router uses the supervisor LLM
        self.supervisor_llm = _get_agent_llm("supervisor")
        self.router_chain = build_router_chain(self.supervisor_llm)
        self.checkpointer = checkpointer
        self.tool_registry = ToolRegistry.from_config("config/tools.yaml")

        self.de_agent = DataEngineeringAgent(
            llm=_get_agent_llm("data_engineering"),
            tools=self.tool_registry.get_tools("data_engineering"),
        )
        self.analytics_agent = AnalyticsAgent(
            llm=_get_agent_llm("analytics"),
            tools=self.tool_registry.get_tools("analytics"),
        )
        self.reporting_agent = ReportingAgent(
            llm=_get_agent_llm("reporting"),
            tools=self.tool_registry.get_tools("reporting"),
        )
        self.code_agent = CodeAgent(
            llm=_get_agent_llm("code"),
            tools=self.tool_registry.get_tools("code"),
        )
        self.skills_agent = SkillsAgent(llm=_get_agent_llm("skills"))
        self.planner_agent = PlannerAgent(llm=_get_agent_llm("planner"))
        self.critic_agent = CriticAgent(llm=_get_agent_llm("critic"))

        self.graph = self._build_graph()

    # ── Node implementations ──────────────────────────────────────────────────

    async def _memory_load_node(self, state: AgentState) -> dict[str, Any]:
        """
        Session start node. Loads:
          - Long-term semantic memory (ChromaDB) relevant to the current query
          - User preferences from PostgreSQL
          - Detects /plan toggle in the user message
        """
        log.info("memory_load.start", thread_id=state.thread_id, user_id=state.user_id)

        message = ""
        if state.messages:
            last = state.messages[-1]
            message = last.content if isinstance(last.content, str) else str(last.content)

        # Check for /plan toggle and strip the prefix for the actual message
        planning_mode = message.lower().startswith("/plan")

        vm = get_vector_memory()
        memory_context = await asyncio.to_thread(
            vm.build_memory_context, message, state.user_id
        )

        profile = get_user_profile()
        user_preferences = await profile.load(state.user_id)

        prefs_context = "\n".join(
            f"  - {k}: {v}" for k, v in user_preferences.items()
        )

        log.info(
            "memory_load.complete",
            has_memory=bool(memory_context),
            planning_mode=planning_mode,
        )

        return {
            "memory_context": memory_context,
            "user_preferences": user_preferences,
            "planning_mode": planning_mode,
            "context": {
                **state.context,
                "user_preferences": user_preferences,
                "memory_loaded": True,
            },
        }

    async def _supervisor_node(self, state: AgentState) -> dict[str, Any]:
        """Route the request and add a brief supervisor acknowledgement."""
        log.info("supervisor.routing", thread_id=state.thread_id)

        # Build enriched message list: prepend memory context + plan if available
        extra_system_parts: list[str] = []
        if state.memory_context:
            extra_system_parts.append(state.memory_context)
        if state.user_preferences:
            prefs_str = "\n".join(f"  - {k}: {v}" for k, v in state.user_preferences.items())
            extra_system_parts.append(f"User preferences:\n{prefs_str}")
        if state.plan:
            plan_str = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(state.plan))
            extra_system_parts.append(f"Execution plan:\n{plan_str}")

        messages_to_route = list(state.messages)
        if extra_system_parts:
            messages_to_route = [
                SystemMessage(content="\n\n".join(extra_system_parts)),
                *messages_to_route,
            ]

        decision: RouterDecision = await self.router_chain.ainvoke(
            {"messages": messages_to_route}
        )

        log.info(
            "supervisor.decision",
            next_agent=decision.next_agent,
            reasoning=decision.reasoning,
            is_complex=decision.is_complex,
        )

        context_update = dict(state.context)
        if decision.requires_followup_reporting:
            context_update["requires_followup_reporting"] = True

        # If complex AND no plan yet AND not already in planning mode → redirect to planner
        next_agent = decision.next_agent
        if decision.is_complex and not state.plan and not state.planning_mode:
            log.info("supervisor.complexity_detected_redirecting_to_planner")
            next_agent = "planner"

        return {
            "next_agent": next_agent,
            "context": context_update,
            "agents_invoked": ["supervisor"],
        }

    async def _planner_node(self, state: AgentState) -> dict[str, Any]:
        log.info("planner.start", thread_id=state.thread_id)
        result = await self.planner_agent.ainvoke(state)
        return {**result, "agents_invoked": ["planner"]}

    async def _de_node(self, state: AgentState) -> dict[str, Any]:
        log.info("agent.data_engineering.start", thread_id=state.thread_id)
        result = await self.de_agent.ainvoke(state)
        return {**result, "agents_invoked": ["data_engineering"]}

    async def _analytics_node(self, state: AgentState) -> dict[str, Any]:
        log.info("agent.analytics.start", thread_id=state.thread_id)
        result = await self.analytics_agent.ainvoke(state)
        return {**result, "agents_invoked": ["analytics"]}

    async def _reporting_node(self, state: AgentState) -> dict[str, Any]:
        log.info("agent.reporting.start", thread_id=state.thread_id)
        result = await self.reporting_agent.ainvoke(state)
        return {**result, "agents_invoked": ["reporting"]}

    async def _code_node(self, state: AgentState) -> dict[str, Any]:
        log.info("agent.code.start", thread_id=state.thread_id)
        result = await self.code_agent.ainvoke(state)
        return {**result, "agents_invoked": ["code"]}

    async def _skills_node(self, state: AgentState) -> dict[str, Any]:
        log.info("agent.skills.start", thread_id=state.thread_id)
        result = await self.skills_agent.ainvoke(state)
        return {**result, "agents_invoked": ["skills"]}

    async def _critic_node(self, state: AgentState) -> dict[str, Any]:
        """
        Evaluate the last sub-agent response.
        If it fails and retries remain, inject critique feedback as a SystemMessage
        so the re-invoked supervisor/sub-agent can self-correct.
        """
        log.info("critic.start", thread_id=state.thread_id, retry=state.critique_retries)
        result = await self.critic_agent.ainvoke(state)

        messages: list = []
        critique = result["critique_result"]
        retries_after = result["critique_retries"]

        if not critique.get("passed") and retries_after <= state.max_critique_retries:
            issues_str = "; ".join(critique.get("issues", []))
            suggestions = critique.get("suggestions", "")
            feedback = (
                f"[CRITIC FEEDBACK — retry {retries_after}/{state.max_critique_retries}]\n"
                f"Issues: {issues_str}\n"
                f"Suggestions: {suggestions}\n"
                "Please address these issues and provide an improved response."
            )
            messages = [SystemMessage(content=feedback)]
            log.info("critic.retry_triggered", score=critique.get("score"), retry=retries_after)

        return {
            **result,
            "messages": messages,
            "agents_invoked": ["critic"],
        }

    async def _memory_save_node(self, state: AgentState) -> dict[str, Any]:
        """
        Session end node. Persists conversation learnings via A-MEM extraction.
        Runs as a fire-and-forget coroutine to avoid adding latency to the response.
        """
        log.info("memory_save.start", thread_id=state.thread_id, user_id=state.user_id)

        conv_lines = []
        for msg in state.messages:
            if not hasattr(msg, "type") or not isinstance(msg.content, str):
                continue
            if msg.type == "human":
                conv_lines.append(f"User: {msg.content}")
            elif msg.type == "ai" and msg.content.strip():
                conv_lines.append(f"Agent: {msg.content}")

        conv_text = "\n".join(conv_lines)

        vm = get_vector_memory()
        asyncio.create_task(
            asyncio.to_thread(
                vm.extract_and_store,
                conv_text,
                state.user_id,
                state.thread_id,
            )
        )

        log.info("memory_save.extraction_scheduled", thread_id=state.thread_id)
        return {}

    async def _finish_node(self, state: AgentState) -> dict[str, Any]:
        """Generate a direct conversational response when no sub-agent is needed."""
        log.info("supervisor.direct_response", thread_id=state.thread_id)

        system_parts = [SUPERVISOR_SYSTEM]
        if state.memory_context:
            system_parts.append(state.memory_context)
        if state.user_preferences:
            prefs_str = "\n".join(f"  - {k}: {v}" for k, v in state.user_preferences.items())
            system_parts.append(f"User preferences:\n{prefs_str}")

        response = await self.supervisor_llm.ainvoke([
            SystemMessage(content="\n\n".join(system_parts)),
            *state.messages,
        ])
        return {"messages": [response], "agents_invoked": ["supervisor"]}

    # ── Graph assembly ────────────────────────────────────────────────────────

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)

        # Register all nodes
        builder.add_node("memory_load", self._memory_load_node)
        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("planner", self._planner_node)
        builder.add_node("finish", self._finish_node)
        builder.add_node("data_engineering", self._de_node)
        builder.add_node("analytics", self._analytics_node)
        builder.add_node("code", self._code_node)
        builder.add_node("reporting", self._reporting_node)
        builder.add_node("skills", self._skills_node)
        builder.add_node("critic", self._critic_node)
        builder.add_node("memory_save", self._memory_save_node)

        # Entry point: always start with memory_load
        builder.set_entry_point("memory_load")

        # After memory_load: /plan toggle → planner, otherwise → supervisor
        builder.add_conditional_edges(
            "memory_load",
            lambda state: "planner" if state.planning_mode else "supervisor",
            {"planner": "planner", "supervisor": "supervisor"},
        )

        # Planner always feeds back into supervisor (with plan in state)
        builder.add_edge("planner", "supervisor")

        # Supervisor routes to one of the sub-agents, planner (complexity redirect), or finish
        builder.add_conditional_edges(
            "supervisor",
            lambda state: state.next_agent,
            {
                "planner": "planner",
                "data_engineering": "data_engineering",
                "analytics": "analytics",
                "code": "code",
                "reporting": "reporting",
                "skills": "skills",
                "FINISH": "finish",
            },
        )

        # finish → memory_save → END
        builder.add_edge("finish", "memory_save")

        # Sub-agents (non-reporting): check analytics→reporting chain, then critic
        for agent_node in ("data_engineering", "analytics", "code", "skills"):
            builder.add_conditional_edges(
                agent_node,
                route_after_agent,
                {"reporting": "reporting", "critic": "critic"},
            )

        # Reporting always → critic
        builder.add_edge("reporting", "critic")

        # After critic: retry via supervisor OR proceed to memory_save
        builder.add_conditional_edges(
            "critic",
            route_after_critic,
            {"supervisor": "supervisor", "memory_save": "memory_save"},
        )

        # Final node → END
        builder.add_edge("memory_save", END)

        return builder.compile(checkpointer=self.checkpointer)

    # ── Public invocation ─────────────────────────────────────────────────────

    async def astream(self, message: str, thread_id: str, user_id: str):
        """
        Yield raw LangGraph astream_events for token-level SSE streaming.
        Used by the /stream FastAPI endpoint — the caller filters event types.
        MLflow logging is skipped on this path (handled by /invoke for batch use).
        """
        from langchain_core.messages import HumanMessage

        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
        initial_state = {
            "messages": [HumanMessage(content=message)],
            "thread_id": thread_id,
            "user_id": user_id,
        }

        async for event in self.graph.astream_events(initial_state, config=config, version="v2"):
            yield event

    async def ainvoke(
        self,
        message: str,
        thread_id: str,
        user_id: str,
    ) -> AgentState:
        """Invoke the graph with MLFlow run logging."""
        from langchain_core.messages import HumanMessage

        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 25,
        }

        initial_state = {
            "messages": [HumanMessage(content=message)],
            "thread_id": thread_id,
            "user_id": user_id,
        }

        final_state = await self.graph.ainvoke(initial_state, config=config)

        try:
            with mlflow.start_run(run_name=f"supervisor_{thread_id[:8]}"):
                mlflow.log_param("thread_id", thread_id)
                mlflow.log_param("user_id", user_id)
                log_supervisor_run(final_state)
        except Exception as mlflow_err:
            log.warning("mlflow.run_failed", error=str(mlflow_err))

        return final_state


@lru_cache(maxsize=1)
def _get_graph_singleton(checkpointer) -> SupervisorGraph:
    return SupervisorGraph(checkpointer=checkpointer)


async def get_graph() -> SupervisorGraph:
    checkpointer = await get_checkpointer()
    return _get_graph_singleton(checkpointer)
