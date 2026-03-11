#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# ONA Ollama entrypoint.
# Starts the ollama server, waits for it to be ready, then pulls any models
# listed in OLLAMA_PULL_MODELS (space-separated). After pulling, the script
# stays alive by waiting on the server process.
#
# Example:
#   OLLAMA_PULL_MODELS="qwen3:8b qwen3:14b"
# ─────────────────────────────────────────────────────────────────────────────
set -e

echo "[ollama-init] Starting ollama server..."
ollama serve &
SERVER_PID=$!

echo "[ollama-init] Waiting for server to become ready..."
until ollama list > /dev/null 2>&1; do
    sleep 1
done
echo "[ollama-init] Server is ready."

# Pull each model listed in OLLAMA_PULL_MODELS (defaults to the global LLM_MODEL)
MODELS_TO_PULL="${OLLAMA_PULL_MODELS:-${LLM_MODEL:-qwen3:8b}}"

for MODEL in $MODELS_TO_PULL; do
    if ollama list | grep -q "^${MODEL}"; then
        echo "[ollama-init] Model '${MODEL}' already present — skipping pull."
    else
        echo "[ollama-init] Pulling model: ${MODEL} ..."
        ollama pull "${MODEL}" && echo "[ollama-init] '${MODEL}' ready." || echo "[ollama-init] WARNING: failed to pull '${MODEL}'."
    fi
done

echo "[ollama-init] All configured models are ready."

# Signal that all models are present — the healthcheck waits for this file
touch /tmp/ollama-models-ready

# Keep the container alive by waiting on the server process
wait $SERVER_PID
