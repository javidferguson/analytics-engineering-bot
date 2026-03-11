"""
Agent service entrypoint.
Exposes a FastAPI server that Chainlit calls to invoke the LangGraph supervisor.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import json

import structlog
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel

import mlflow

from observability.mlflow_tracker import log_supervisor_run, setup_mlflow
from supervisor.graph import get_graph

log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize dependencies on startup."""
    log.info("agent.startup")
    setup_mlflow()
    app.state.graph = await get_graph()
    log.info("agent.ready")
    yield
    log.info("agent.shutdown")


app = FastAPI(
    title="ONA Agent Service",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,   # Disable Swagger UI in production
    redoc_url=None,
)

# Only allow requests from the Chainlit container
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("CHAINLIT_ORIGIN", "http://chainlit:8000")],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


class InvokeRequest(BaseModel):
    message: str
    thread_id: str
    user_id: str


class InvokeResponse(BaseModel):
    response: str
    artifacts: list[dict]
    agents_invoked: list[str]


async def _log_stream_to_mlflow(thread_id: str, user_id: str, state_dict: dict) -> None:
    """Fire-and-forget MLflow logging for the streaming path."""
    try:
        with mlflow.start_run(run_name=f"supervisor_{thread_id[:8]}"):
            mlflow.log_param("thread_id", thread_id)
            mlflow.log_param("user_id", user_id)
            log_supervisor_run(state_dict)
    except Exception as e:
        log.warning("mlflow.stream_log_failed", error=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/invoke", response_model=InvokeResponse)
async def invoke(request: InvokeRequest):
    """Main entrypoint — invoke the supervisor graph."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    graph = app.state.graph
    try:
        final_state = await graph.ainvoke(
            message=request.message,
            thread_id=request.thread_id,
            user_id=request.user_id,
        )
    except Exception as e:
        log.error("invoke.error", error=str(e), thread_id=request.thread_id)
        # Return the error as a visible agent message rather than an HTTP 500
        # so the user sees a clear explanation in the Chainlit UI.
        return InvokeResponse(
            response=(
                f"I ran into an error while processing your request:\n\n"
                f"```\n{e}\n```\n\n"
                "Check that all required credentials and data sources are configured in your `.env` file."
            ),
            artifacts=[],
            agents_invoked=[],
        )

    # Extract the last AI message as the response
    last_ai_content = ""
    for msg in reversed(final_state.get("messages", [])):
        if hasattr(msg, "type") and msg.type == "ai":
            last_ai_content = msg.content if isinstance(msg.content, str) else str(msg.content)
            break

    return InvokeResponse(
        response=last_ai_content,
        artifacts=final_state.get("artifacts", []),
        agents_invoked=final_state.get("agents_invoked", []),
    )


@app.post("/stream")
async def stream_invoke(request: InvokeRequest):
    """
    SSE streaming endpoint — yields tokens as they generate.
    Events are newline-delimited JSON with a 'type' field:
      token  — LLM text chunk (content: str)
      step   — agent node started (agent: str)
      done   — graph finished (artifacts: list, agents_invoked: list)
      error  — exception message (message: str)
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    graph = app.state.graph

    # captured is a closure dict so the BackgroundTask can read final_output
    # that was set during streaming, without needing a second graph invocation.
    captured: dict = {"final_output": {}}

    async def generate():
        try:
            async for event in graph.astream(
                request.message, request.thread_id, request.user_id
            ):
                kind = event["event"]

                # Stream individual LLM text tokens.
                # Exclude structured-output nodes — supervisor emits RouterDecision JSON,
                # critic emits CritiqueResult JSON; neither is user-facing text.
                if kind == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    content = getattr(chunk, "content", "") if chunk else ""
                    node = event.get("metadata", {}).get("langgraph_node", "unknown")
                    if node in ("supervisor", "critic", "planner"):
                        continue  # skip internal structured-output nodes
                    if isinstance(content, str) and content:
                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"

                # Emit agent step progress so Chainlit can update the Step label live
                elif kind == "on_chain_start":
                    node = event.get("metadata", {}).get("langgraph_node", "")
                    if node in (
                        "data_engineering", "analytics", "code", "reporting",
                        "skills", "planner", "critic", "memory_load",
                    ):
                        yield f"data: {json.dumps({'type': 'step', 'agent': node})}\n\n"

                # Capture final state + emit done metadata when the top-level graph completes
                elif kind == "on_chain_end":
                    output = event.get("data", {}).get("output") or {}
                    if isinstance(output, dict) and "agents_invoked" in output:
                        captured["final_output"] = output  # store for BackgroundTask
                        yield f"data: {json.dumps({'type': 'done', 'artifacts': output.get('artifacts', []), 'agents_invoked': output.get('agents_invoked', [])})}\n\n"

        except Exception as e:
            log.error("stream.error", error=str(e))
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        yield "data: [DONE]\n\n"

    async def _mlflow_background():
        """Runs after streaming completes via Starlette BackgroundTask."""
        if captured["final_output"]:
            await _log_stream_to_mlflow(
                request.thread_id, request.user_id, captured["final_output"]
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        background=BackgroundTask(_mlflow_background),
    )


@app.get("/artifacts/{filename}")
async def serve_artifact(filename: str):
    """Serve generated PDF/HTML artifacts for download."""
    artifacts_dir = os.getenv("ARTIFACTS_DIR", "/app/artifacts")
    # Prevent path traversal
    safe_filename = os.path.basename(filename)
    file_path = os.path.join(artifacts_dir, safe_filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Artifact not found.")

    media_type = "application/pdf" if safe_filename.endswith(".pdf") else "text/html"
    return FileResponse(file_path, media_type=media_type, filename=safe_filename)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8080,
        workers=1,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
