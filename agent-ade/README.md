# ONA — Data Engineering AI Agent

A production-ready, containerized multi-agent AI system for data engineering, analytics, and reporting.

## Architecture

```
User (Browser)
    │ port 8000 only
    ▼
┌─────────────────────────────────────────────────────┐
│  Chainlit UI (auth, rate limiting, file uploads,    │
│               artifact delivery)                    │
└──────────────────────┬──────────────────────────────┘
                       │ internal HTTP
                       ▼
┌─────────────────────────────────────────────────────┐
│  LangGraph Supervisor                                │
│    ├── Data Engineering Agent (ReACT)               │
│    ├── Analytics & Insights Agent (ReACT)           │
│    ├── Code Agent (ReACT)                           │
│    └── Reporting Agent (ReACT)                      │
├──────────────────────────────────────────────────────┤
│  Memory: PostgreSQL checkpoints + ChromaDB vectors   │
│  Observability: LangFuse traces + MLFlow metrics     │
│  Cache/Rate limit: Redis                             │
└──────────────────────────────────────────────────────┘
```

## Data Sources

| Source | Type |
|---|---|
| PostgreSQL | OLTP / Data warehouse |
| Google BigQuery | Cloud data warehouse (including public datasets) |
| Amazon Redshift | Cloud data warehouse |
| AWS Athena | Serverless query / S3 |
| DuckDB | Local files (CSV, Parquet, JSON) |

## Quick Start

### 1. Prerequisites

- Docker Desktop or OrbStack
- Docker Compose v2+
- Python 3.12+ (for password hashing utility only)

### 2. Configure

```bash
make setup          # Creates .env from .env.example
```

Edit `.env` and fill in:
- LLM API key (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`)
- All `*_PASSWORD` and secret values
- Data warehouse connection strings
- Metabase URL and credentials

**Generate a Chainlit user password hash:**
```bash
make hash-password
# Enter your password when prompted, then add to .env:
# CHAINLIT_USERS=admin:the_hash_output
```

**Generate LangFuse keys:**
```bash
python3 -c "import secrets; print('PK:', secrets.token_hex(16)); print('SK:', secrets.token_hex(32))"
```

### 3. Run

```bash
make up             # Production mode (only port 8000 exposed)
make dev            # Dev mode (debug ports + hot reload)
```

### 4. Access

| Service | URL | Notes |
|---|---|---|
| Chat UI | http://localhost:8000 | Public |
| LangFuse | http://localhost:3000 | Dev only / SSH tunnel in prod |
| MLFlow | http://localhost:5000 | Dev only / SSH tunnel in prod |

---

## Code Agent — Reviewing a Repository

The Code Agent can search, read, and edit files in any mounted codebase using three tools:
- **Semantic search** — find code by meaning ("where is auth handled?")
- **Grep** — exact text or regex search across files
- **Read file** — read any file with optional line offsets

### Setup

1. Uncomment the workspace volume in `docker-compose.override.yml` and point it at your repo:
   ```yaml
   agent:
     volumes:
       - /path/to/your/repo:/app/workspace:ro
     environment:
       - CODEBASE_PATH=/app/workspace
   ```
   Or set `CODEBASE_PATH` in `.env` to match.

2. Restart the agent: `docker compose restart agent`

3. On first query, the Code Agent indexes the codebase into ChromaDB automatically — no manual step needed.

### Example interactions

- *"Search the codebase for where authentication is handled"*
- *"Read the file src/api/routes.py"*
- *"Find all usages of the function calculate_revenue"*
- *"What does the DataPipeline class do?"*

### Supported file types for indexing

`.py`, `.js`, `.ts`, `.tsx`, `.jsx`, `.sql`, `.yaml`, `.yml`, `.md`, `.json`

Python files are chunked by `def`/`class` boundaries for better search precision. All other types use character-based chunking.

> **Note:** The `:ro` (read-only) flag on the volume mount is recommended for safety — it prevents the agent from writing back to your repo. Remove it only if you want the agent to make edits.

---

## Working with Data

### File Upload via the Chat UI

Attach files directly in the Chainlit chat (drag-and-drop or the paperclip icon).
Supported formats: `.parquet`, `.csv`, `.json`, `.jsonl`, `.xlsx`, `.xls`, `.txt`

Files are saved to a shared Docker volume (`/app/data/`) that both the UI and agent
containers can access. The agent is automatically informed of the file path and will
query it without any extra instructions from you.

**Example interactions after uploading `sales.parquet`:**
- *"Summarize this dataset"* — profiles columns, row count, nulls
- *"Show me total revenue by region"* — queries the file with DuckDB
- *"Generate an HTML report with a bar chart of monthly sales"* — upload → analyze → report in one shot

### Dropping Files Manually (Dev Mode)

In `make dev` mode, the `./data/` folder in the project root is bind-mounted into
both containers. Simply copy files there — no upload needed:

```bash
cp ~/Downloads/sales.parquet agent-ade/data/
# Immediately available inside the container at /app/data/sales.parquet
```

### Querying Uploaded Files with DuckDB

DuckDB reads Parquet, CSV, and JSON natively — no `CREATE TABLE` required:

```sql
-- Query a parquet file directly
SELECT * FROM read_parquet('/app/data/sales.parquet') LIMIT 10;

-- Query a CSV
SELECT region, SUM(revenue) FROM read_csv('/app/data/sales.csv') GROUP BY region;

-- Persist to a DuckDB table for repeated use
CREATE TABLE sales AS SELECT * FROM read_parquet('/app/data/sales.parquet');
```

The agent handles all of this automatically based on your natural language request.

### Querying BigQuery Public Datasets

BigQuery hosts hundreds of free public datasets under the `bigquery-public-data` project.
You can query them using your own GCP project (which handles billing for compute — the
data itself is free within BigQuery's free tier of 1 TB/month).

**Setup:**
1. Create a GCP service account with the `BigQuery Job User` and `BigQuery Data Viewer` roles
2. Download the JSON key and place it in `agent-ade/secrets/gcp-sa-key.json`
3. Set in `.env`:
   ```
   GOOGLE_APPLICATION_CREDENTIALS=/app/secrets/gcp-sa-key.json
   BIGQUERY_PROJECT_ID=your-gcp-project-id
   ```
4. Mount the secrets folder in `docker-compose.override.yml`:
   ```yaml
   agent:
     volumes:
       - ./secrets:/app/secrets:ro
   ```

**Example queries to try in the chat:**
- *"Query the BigQuery public dataset bigquery-public-data.chicago_taxi_trips.taxi_trips and show me average fare by payment type for 2023"*
- *"Show me the top 10 most common baby names from bigquery-public-data.usa_names.usa_1910_2013"*

The agent constructs and runs queries like:
```sql
SELECT
  payment_type,
  COUNT(*)             AS trip_count,
  ROUND(AVG(fare), 2)  AS avg_fare
FROM `bigquery-public-data.chicago_taxi_trips.taxi_trips`
WHERE EXTRACT(YEAR FROM trip_start_timestamp) = 2023
GROUP BY payment_type
ORDER BY trip_count DESC
```

---

## Security

- Only **port 8000** (Chainlit) is published to the host in production
- All inter-service communication is on an isolated Docker bridge network
- Database credentials use environment variables (never hardcoded)
- Data warehouse connections use read-only users
- Python code execution is sandboxed via `RestrictedPython`
- Rate limiting: Redis token bucket per user session
- Chainlit auth: SHA-256 hashed passwords
- Uploaded files are validated by extension before being saved

## Adding a New Tool

1. Create your tool function in `services/agent/tools/<category>/your_tool.py`
2. Decorate with `@tool` from `langchain_core.tools`
3. Register in `config/tools.yaml` under the appropriate agent

No changes to agent code are needed.

## Observability

**LangFuse** (http://localhost:3000 in dev):
- Full trace trees for every LangGraph execution
- LLM call details: prompts, completions, token usage, latency
- Session and user-level views

**MLFlow** (http://localhost:5000 in dev):
- Per-run metrics: message count, artifacts generated, agents invoked
- Auto-logged LangChain inputs/outputs via `mlflow.langchain.autolog()`

## Project Structure

```
agent-ade/
├── docker-compose.yml              # Production services
├── docker-compose.override.yml     # Dev overrides
├── .env.example                    # Configuration template
├── Makefile                        # Developer convenience commands
├── data/                           # Input data files (CSV, Parquet, JSON)
│   └── .gitkeep                    # data files are gitignored
├── config/
│   └── tools.yaml                  # Tool registry
├── infra/
│   └── postgres/init.sh            # DB schema initialization
└── services/
    ├── chainlit/                   # Chat UI + file upload handler
    │   └── .chainlit/config.toml   # Upload settings (file types, size limits)
    ├── agent/                      # LangGraph supervisor + agents
    │   ├── supervisor/             # Graph, router, state
    │   ├── agents/                 # Sub-agents (ReACT)
    │   │   ├── data_engineering.py
    │   │   ├── analytics.py
    │   │   ├── code.py             # Codebase search, file read/edit, grep
    │   │   └── reporting.py
    │   ├── tools/                  # Tool implementations
    │   │   ├── database/           # DB connectors (PG, BQ, Redshift, Athena, DuckDB)
    │   │   ├── code/               # executor.py, search.py, files.py
    │   │   └── reporting/          # Metabase, PDF, HTML
    │   ├── memory/                 # Checkpointer + vector store
    │   └── observability/          # MLFlow tracker
    └── mlflow/                     # MLFlow server
```
