#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# ONA — PostgreSQL initialization script
# Runs once on first container start (via docker-entrypoint-initdb.d).
# Environment variables are available here from docker-compose.
# ─────────────────────────────────────────────────────────────────────────────
set -e

POSTGRES_APP_PASSWORD="${POSTGRES_APP_PASSWORD:-changeme_app}"
MLFLOW_DB_PASSWORD="${MLFLOW_DB_PASSWORD:-changeme_mlflow}"
LANGFUSE_DB_PASSWORD="${LANGFUSE_DB_PASSWORD:-changeme_langfuse}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL

-- ── Application users ────────────────────────────────────────────────────────
CREATE USER ona_app WITH PASSWORD '${POSTGRES_APP_PASSWORD}' NOCREATEDB NOCREATEROLE;
CREATE USER mlflow_user WITH PASSWORD '${MLFLOW_DB_PASSWORD}' NOCREATEDB NOCREATEROLE;
CREATE USER langfuse_user WITH PASSWORD '${LANGFUSE_DB_PASSWORD}' NOCREATEDB NOCREATEROLE;

-- ── Additional databases ─────────────────────────────────────────────────────
CREATE DATABASE mlflow OWNER mlflow_user;
CREATE DATABASE langfuse OWNER langfuse_user;

-- ── Permissions on memory DB ─────────────────────────────────────────────────
GRANT ALL PRIVILEGES ON DATABASE ona_memory TO ona_app;

EOSQL

# Connect to ona_memory and set up schema
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "ona_memory" <<-EOSQL

GRANT ALL ON SCHEMA public TO ona_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO ona_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON SEQUENCES TO ona_app;

-- ── Conversation history ─────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS conversations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    title           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_conversations_thread_id ON conversations(thread_id);
CREATE INDEX IF NOT EXISTS idx_conversations_user_id   ON conversations(user_id);

-- ── Generated artifacts ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS artifacts (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id       TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    artifact_type   TEXT NOT NULL CHECK (artifact_type IN ('pdf', 'html', 'csv', 'metabase')),
    filename        TEXT NOT NULL,
    file_path       TEXT,
    metabase_url    TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_artifacts_thread_id ON artifacts(thread_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_user_id   ON artifacts(user_id);

-- ── User preferences ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id                 TEXT PRIMARY KEY,
    preferred_datasource    TEXT DEFAULT 'postgres',
    preferred_output_format TEXT DEFAULT 'html',
    timezone                TEXT DEFAULT 'UTC',
    metadata                JSONB DEFAULT '{}',
    updated_at              TIMESTAMPTZ DEFAULT NOW()
);

-- ── Agent run audit log ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_runs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    thread_id           TEXT NOT NULL,
    user_id             TEXT NOT NULL,
    agent_type          TEXT NOT NULL,
    mlflow_run_id       TEXT,
    langfuse_trace_id   TEXT,
    input_tokens        INTEGER,
    output_tokens       INTEGER,
    duration_ms         INTEGER,
    status              TEXT DEFAULT 'running' CHECK (status IN ('running', 'completed', 'failed')),
    error_message       TEXT,
    started_at          TIMESTAMPTZ DEFAULT NOW(),
    completed_at        TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_thread_id ON agent_runs(thread_id);
CREATE INDEX IF NOT EXISTS idx_agent_runs_status    ON agent_runs(status);

GRANT ALL ON ALL TABLES    IN SCHEMA public TO ona_app;
GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO ona_app;

EOSQL

echo "ONA database initialization complete."
