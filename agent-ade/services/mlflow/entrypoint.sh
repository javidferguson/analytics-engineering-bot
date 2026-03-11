#!/bin/sh
set -e

# Fix ownership of the volume-mounted artifacts directory.
# This runs as root (before privilege drop) so it works even when Docker
# initialises a fresh volume as root:root with 755 permissions.
chown -R mlflowuser:mlflowuser /mlflow/artifacts

# Drop privileges and exec MLflow — gosu replaces the shell process entirely
# so signals (SIGTERM, etc.) reach the MLflow server directly.
exec gosu mlflowuser mlflow server \
    --backend-store-uri "${MLFLOW_BACKEND_STORE_URI}" \
    --artifacts-destination "${MLFLOW_ARTIFACT_ROOT}" \
    --host "${MLFLOW_SERVER_HOST:-0.0.0.0}" \
    --port "${MLFLOW_SERVER_PORT:-5000}" \
    --workers 2
