"""
MLFlow integration for experiment tracking and agent run metrics.
"""
from __future__ import annotations

import json
import os
from typing import Any

import mlflow
import structlog

log = structlog.get_logger(__name__)


def setup_mlflow() -> None:
    """Configure MLFlow tracking at application startup."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("ONA-DataEngineeringAgent")

        mlflow.langchain.autolog()

        # Note: mlflow.langchain.autolog() is intentionally disabled — it creates
        # ContextVar conflicts in async environments and leaves runs active in the UI.
        # Per-run metrics are logged explicitly via log_supervisor_run() instead.
        log.info("mlflow.configured", tracking_uri=tracking_uri)
    except Exception as e:
        log.warning("mlflow.setup_failed", tracking_uri=tracking_uri, error=str(e))


def log_supervisor_run(final_state: Any) -> None:
    """
    Log per-run metrics, params, and conversation artifacts to the active MLFlow run.

    final_state is a dict returned by LangGraph's ainvoke(). Keys match AgentState fields.
    """
    try:
        # ── Pull fields from the state dict ───────────────────────────────────
        messages: list = final_state.get("messages", []) if isinstance(final_state, dict) else []
        agents_invoked: list = final_state.get("agents_invoked", []) if isinstance(final_state, dict) else []
        artifacts: list = final_state.get("artifacts", []) if isinstance(final_state, dict) else []

        # ── Classify messages by type ─────────────────────────────────────────
        human_msgs = [m for m in messages if getattr(m, "type", "") == "human"]
        ai_msgs    = [m for m in messages if getattr(m, "type", "") == "ai"]
        tool_msgs  = [m for m in messages if getattr(m, "type", "") == "tool"]

        # ── Token usage — summed across all AI messages ───────────────────────
        total_input_tokens  = 0
        total_output_tokens = 0
        model_name = ""
        for msg in ai_msgs:
            # LangChain 1.x: usage_metadata dict
            usage = getattr(msg, "usage_metadata", None) or {}
            total_input_tokens  += usage.get("input_tokens", 0)
            total_output_tokens += usage.get("output_tokens", 0)
            # Fallback: response_metadata (OpenAI style)
            if not usage:
                rmeta = getattr(msg, "response_metadata", {}) or {}
                tu = rmeta.get("token_usage", {})
                total_input_tokens  += tu.get("prompt_tokens", 0)
                total_output_tokens += tu.get("completion_tokens", 0)
            if not model_name:
                rmeta = getattr(msg, "response_metadata", {}) or {}
                model_name = rmeta.get("model_name", rmeta.get("model", ""))

        total_tokens = total_input_tokens + total_output_tokens

        # ── Core metrics ──────────────────────────────────────────────────────
        mlflow.log_metric("message_count",        len(messages))
        mlflow.log_metric("ai_message_count",     len(ai_msgs))
        mlflow.log_metric("tool_call_count",      len(tool_msgs))
        mlflow.log_metric("artifact_count",       len(artifacts))
        mlflow.log_metric("agents_invoked_count", len(set(agents_invoked)))
        mlflow.log_metric("input_tokens",         total_input_tokens)
        mlflow.log_metric("output_tokens",        total_output_tokens)
        mlflow.log_metric("total_tokens",         total_tokens)

        # ── Params ────────────────────────────────────────────────────────────
        mlflow.log_param("agents_sequence", " -> ".join(agents_invoked))
        if model_name:
            mlflow.log_param("model", model_name)
        for agent in set(agents_invoked):
            mlflow.log_param(f"used_{agent}", True)
        for i, artifact in enumerate(artifacts):
            mlflow.log_param(f"artifact_{i}_type", artifact.get("type", "unknown"))

        # Truncated preview params (MLflow param limit: 500 chars)
        if human_msgs:
            question = _msg_content(human_msgs[0])
            mlflow.log_param("user_question", question[:500])
        if ai_msgs:
            answer = _msg_content(ai_msgs[-1])
            mlflow.log_param("final_response_preview", answer[:500])

        # ── Full conversation as a text artifact ──────────────────────────────
        convo_lines = []
        for msg in messages:
            role    = getattr(msg, "type", "unknown").upper()
            content = _msg_content(msg)
            name    = getattr(msg, "name", "") or ""
            header  = f"[{role}]" + (f" ({name})" if name else "")
            convo_lines.append(f"{header}\n{content}\n")
        mlflow.log_text("\n---\n".join(convo_lines), "conversation.txt")

        # ── Tool calls summary ────────────────────────────────────────────────
        tool_calls_data = []
        for msg in ai_msgs:
            for tc in (getattr(msg, "tool_calls", None) or []):
                tool_calls_data.append({
                    "tool": tc.get("name", ""),
                    "args": tc.get("args", {}),
                })
        if tool_calls_data:
            mlflow.log_text(json.dumps(tool_calls_data, indent=2), "tool_calls.json")

    except Exception as e:
        log.warning("mlflow.log_failed", error=str(e))


def _msg_content(msg: Any) -> str:
    """Safely extract string content from a LangChain message."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Multi-modal content blocks — extract text parts only
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)
