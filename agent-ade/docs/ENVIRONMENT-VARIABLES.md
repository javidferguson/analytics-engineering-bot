# ONA — Environment Variables Reference

All configuration is managed via the `.env` file in the project root.
Copy `.env.example` to `.env` and fill in the values before running `make up` or `make dev`.

---

## Required Environment Variables

### Infrastructure — required for all containers to boot

| Variable | Required | Description |
|---|---|---|
| `POSTGRES_ADMIN_PASSWORD` | Yes | PostgreSQL root user password |
| `POSTGRES_APP_PASSWORD` | Yes | App DB user (`ona_app`) password |
| `MLFLOW_DB_PASSWORD` | Yes | MLFlow's PostgreSQL user password |
| `LANGFUSE_DB_PASSWORD` | Yes | LangFuse's PostgreSQL user password |
| `REDIS_PASSWORD` | Yes | Redis auth password |
| `CHROMADB_TOKEN` | Yes | ChromaDB bearer token |

### LangFuse — required for tracing to work

| Variable | Required | Description |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY` | Yes | Agent → LangFuse auth (format: `pk-lf-...`) |
| `LANGFUSE_SECRET_KEY` | Yes | Agent → LangFuse auth (format: `sk-lf-...`) |
| `LANGFUSE_NEXTAUTH_SECRET` | Yes | LangFuse session signing key (32+ chars) |
| `LANGFUSE_SALT` | Yes | LangFuse password hashing salt |
| `LANGFUSE_ADMIN_EMAIL` | Yes | Your login email for the LangFuse UI |
| `LANGFUSE_ADMIN_PASSWORD` | Yes | Your login password for the LangFuse UI |

### Chainlit — required for the UI to work

| Variable | Required | Description |
|---|---|---|
| `CHAINLIT_AUTH_SECRET` | Yes | Session signing key |
| `CHAINLIT_USERS` | Yes | `username:sha256_hash` — at least one user |

### LLM Provider — one required

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | One or the other | OpenAI API key |
| `ANTHROPIC_API_KEY` | One or the other | Anthropic API key |
| `LLM_PROVIDER` | No | `openai` or `anthropic` (default: `openai`) |
| `LLM_MODEL` | No | Model name (default: `gpt-4o`) |

### Data Sources — at least one required to query data

| Variable | Required for | Description |
|---|---|---|
| `DW_POSTGRES_HOST` | PostgreSQL | Warehouse host |
| `DW_POSTGRES_PORT` | PostgreSQL | Port (default: `5432`) |
| `DW_POSTGRES_DB` | PostgreSQL | Database name |
| `DW_POSTGRES_USER` | PostgreSQL | Read-only user |
| `DW_POSTGRES_PASSWORD` | PostgreSQL | Password |
| `GOOGLE_APPLICATION_CREDENTIALS` | BigQuery | Path to SA key JSON inside container |
| `BIGQUERY_PROJECT_ID` | BigQuery | GCP project ID (billing target) |
| `REDSHIFT_HOST` | Redshift | Cluster endpoint |
| `REDSHIFT_PORT` | Redshift | Port (default: `5439`) |
| `REDSHIFT_DB` | Redshift | Database name |
| `REDSHIFT_USER` | Redshift | Read-only user |
| `REDSHIFT_PASSWORD` | Redshift | Password |
| `AWS_ACCESS_KEY_ID` | Athena | AWS credentials |
| `AWS_SECRET_ACCESS_KEY` | Athena | AWS credentials |
| `AWS_DEFAULT_REGION` | Athena | e.g. `us-east-1` |
| `ATHENA_S3_STAGING_DIR` | Athena | S3 path for query results |
| `ATHENA_DATABASE` | Athena | Glue database name |
| `DUCKDB_PATH` | DuckDB | No | Path to `.duckdb` file (default: `/app/data/local.duckdb`) |

### Code Agent — optional, only needed for codebase review

| Variable | Required | Description |
|---|---|---|
| `CODEBASE_PATH` | No | Path inside the agent container where the repo is mounted (default: `/app/workspace`) |

Mount your repo as a read-only volume in `docker-compose.override.yml`:
```yaml
agent:
  volumes:
    - /path/to/your/repo:/app/workspace:ro
  environment:
    - CODEBASE_PATH=/app/workspace
```

### Reporting — optional, only needed for Metabase integration

| Variable | Required | Description |
|---|---|---|
| `METABASE_URL` | No | e.g. `https://metabase.yourorg.com` |
| `METABASE_USERNAME` | No | Metabase login email |
| `METABASE_PASSWORD` | No | Metabase login password |

### Rate limiting — optional

| Variable | Required | Description |
|---|---|---|
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | No | Per-user limit (default: `20`) |

---

## One-shot Generator for Local Dev

Run this once, paste the output into your `.env`, then add your real API key
and at least one data source connection.

```python
python3 -c "
import secrets, hashlib

my_password = 'admin123'   # Change this — it becomes your Chainlit login password
pw_hash = hashlib.sha256(my_password.encode()).hexdigest()

print('# ── LLM ──────────────────────────────────────────────────')
print('OPENAI_API_KEY=sk-...')
print('LLM_PROVIDER=openai')
print('LLM_MODEL=gpt-4o')
print()
print('# ── PostgreSQL ───────────────────────────────────────────')
print('POSTGRES_ADMIN_PASSWORD=' + secrets.token_hex(16))
print('POSTGRES_APP_PASSWORD='   + secrets.token_hex(16))
print('MLFLOW_DB_PASSWORD='      + secrets.token_hex(16))
print('LANGFUSE_DB_PASSWORD='    + secrets.token_hex(16))
print()
print('# ── Redis ───────────────────────────────────────────────')
print('REDIS_PASSWORD='          + secrets.token_hex(16))
print()
print('# ── ChromaDB ────────────────────────────────────────────')
print('CHROMADB_TOKEN='          + secrets.token_hex(16))
print()
print('# ── LangFuse ────────────────────────────────────────────')
print('LANGFUSE_PUBLIC_KEY=pk-lf-'   + secrets.token_hex(16))
print('LANGFUSE_SECRET_KEY=sk-lf-'   + secrets.token_hex(32))
print('LANGFUSE_NEXTAUTH_SECRET='    + secrets.token_hex(24))
print('LANGFUSE_SALT='               + secrets.token_hex(16))
print('LANGFUSE_ADMIN_EMAIL=admin@local.dev')
print('LANGFUSE_ADMIN_PASSWORD='     + secrets.token_hex(12))
print()
print('# ── Chainlit ────────────────────────────────────────────')
print('CHAINLIT_AUTH_SECRET='        + secrets.token_hex(24))
print('CHAINLIT_USERS=admin:'        + pw_hash)
print('# Chainlit login: admin / ' + my_password)
print()
print('# ── DuckDB (local files — works with no external warehouse) ──')
print('DUCKDB_PATH=/app/data/local.duckdb')
"
```

> **Tip:** The only value this cannot generate is your `OPENAI_API_KEY` (or Anthropic
> equivalent). For a quick first test with no external data warehouse, the DuckDB
> line above is sufficient — upload a CSV or Parquet file through the UI and the
> agent will be fully operational.

---

## Notes

### Chainlit password hashing

The `CHAINLIT_USERS` value uses SHA-256 hashed passwords. Use `make hash-password`
to generate a hash interactively, or run:

```bash
python3 -c "import hashlib; print(hashlib.sha256(b'yourpassword').hexdigest())"
```

Multiple users are comma-separated:
```
CHAINLIT_USERS=alice:hash1,bob:hash2
```

### BigQuery service account key

Place the GCP service account JSON key at `secrets/gcp-sa-key.json` (the `secrets/`
directory is gitignored). The service account needs:
- `BigQuery Job User` — to run queries against your project
- `BigQuery Data Viewer` — to read public and private datasets

Mount it into the agent container in `docker-compose.override.yml`:
```yaml
agent:
  volumes:
    - ./secrets:/app/secrets:ro
```

Then set in `.env`:
```
GOOGLE_APPLICATION_CREDENTIALS=/app/secrets/gcp-sa-key.json
BIGQUERY_PROJECT_ID=your-gcp-project-id
```

### LangFuse keys

The `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are auto-seeded into LangFuse
on first boot via the `LANGFUSE_INIT_*` environment variables — no manual LangFuse
setup is needed. The values you generate above will work immediately.
