"""
Critic / Reflection Agent.
Evaluates sub-agent responses against the original user intent and plan.

Pattern: LLM-as-Judge with structured output (Reflexion / LangGraph reflection pattern).
Uses a fixed max-retry ceiling to prevent infinite loops.
Score threshold: >= 0.8 passes. Below that, issues + suggestions are injected into
the message history so the re-invoked sub-agent can self-correct.
"""
from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field

from supervisor.state import AgentState

log = structlog.get_logger(__name__)

CRITIC_SYSTEM = """You are a quality evaluator for ONA, a data engineering AI assistant.

Evaluate whether the agent's response fully and correctly addresses the user's request.

Evaluation criteria:
1. Completeness  — Does it fully answer what was asked, including all sub-parts?
2. Accuracy      — Is the SQL/code/analysis correct and well-reasoned?
3. Relevance     — Does it stay focused on the actual request?
4. Safety        — Does it avoid SQL/code that could corrupt or delete data unintentionally?

Scoring guide:
- 1.0: Perfect, complete, accurate response
- 0.8: Good response with minor gaps — PASS
- 0.6: Partial response, missing key elements — FAIL
- 0.4: Significantly incomplete or potentially incorrect — FAIL
- 0.0: Did not address the request at all — FAIL

Be strict on accuracy for data work. Be lenient on style/formatting.
"""

PASS_THRESHOLD = 0.8


class CritiqueResult(BaseModel):
    """Structured output from the CriticAgent."""

    passed: bool = Field(description="True if the response meets quality standards (score >= 0.8)")
    issues: list[str] = Field(
        default_factory=list,
        description="Specific, actionable problems found in the response",
    )
    suggestions: str = Field(
        default="",
        description="Concrete suggestions for how the agent should improve its response",
    )
    score: float = Field(description="Quality score from 0.0 to 1.0")


class CriticAgent:
    """Evaluates the last agent response and produces a structured CritiqueResult."""

    def __init__(self, llm: Any):
        self.llm = llm.with_structured_output(CritiqueResult)

    async def ainvoke(self, state: AgentState) -> dict[str, Any]:
        # Find the original user request (first human message)
        original_request = ""
        for msg in state.messages:
            if hasattr(msg, "type") and msg.type == "human":
                original_request = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

        # Find the last substantive AI response
        last_ai_response = ""
        for msg in reversed(state.messages):
            if hasattr(msg, "type") and msg.type == "ai":
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                if content.strip():
                    last_ai_response = content
                    break

        plan_section = ""
        if state.plan:
            plan_section = "\n\nExecution plan that was followed:\n" + "\n".join(
                f"  {i+1}. {step}" for i, step in enumerate(state.plan)
            )

        prompt = [
            SystemMessage(content=CRITIC_SYSTEM),
            SystemMessage(
                content=(
                    f"Original user request:\n{original_request}"
                    f"{plan_section}"
                    f"\n\nAgent response to evaluate:\n\n{last_ai_response[:4000]}"
                )
            ),
        ]

        result: CritiqueResult = await self.llm.ainvoke(prompt)

        log.info(
            "critic.evaluated",
            passed=result.passed,
            score=result.score,
            issues_count=len(result.issues),
            retry_attempt=state.critique_retries + 1,
        )

        return {
            "critique_result": result.model_dump(),
            "critique_retries": state.critique_retries + 1,
        }
