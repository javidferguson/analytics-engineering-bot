"""
Database tools — shared across data engineering and analytics agents.
All tools use the abstract connector interface; the user specifies which
datasource to target via the `datasource` parameter.
"""
from __future__ import annotations

import os
from typing import Any, Literal

import pandas as pd
import structlog
from langchain_core.tools import tool
from pydantic import BaseModel, Field

log = structlog.get_logger(__name__)

DatasourceAlias = Literal["postgres", "bigquery", "redshift", "athena", "duckdb"]


def _get_connector(datasource: DatasourceAlias):
    """Factory — returns the appropriate connector for the requested datasource."""
    if datasource == "postgres":
        from tools.database.postgres import PostgresConnector
        return PostgresConnector()
    if datasource == "bigquery":
        from tools.database.bigquery import BigQueryConnector
        return BigQueryConnector()
    if datasource == "redshift":
        from tools.database.redshift import RedshiftConnector
        return RedshiftConnector()
    if datasource == "athena":
        from tools.database.athena import AthenaConnector
        return AthenaConnector()
    if datasource == "duckdb":
        from tools.database.duckdb import DuckDBConnector
        return DuckDBConnector()
    raise ValueError(f"Unknown datasource: {datasource}")


# ── Tool: Schema Inspector ────────────────────────────────────────────────────

class SchemaInspectorInput(BaseModel):
    datasource: DatasourceAlias = Field(description="Which data source to inspect")
    schema_name: str | None = Field(None, description="Schema/dataset name (optional)")
    table_name: str | None = Field(None, description="Specific table to inspect (optional — omit to list all tables)")


@tool(args_schema=SchemaInspectorInput)
def schema_inspector_tool(
    datasource: DatasourceAlias,
    schema_name: str | None = None,
    table_name: str | None = None,
) -> str:
    """Inspect the schema of a data source. Returns tables and columns with types."""
    connector = _get_connector(datasource)
    try:
        if table_name:
            result = connector.describe_table(schema_name, table_name)
        else:
            result = connector.list_tables(schema_name)
        return result
    except Exception as e:
        log.error("schema_inspector.error", datasource=datasource, error=str(e))
        return f"Error inspecting schema on {datasource}: {e}"


# ── Tool: Query Runner ────────────────────────────────────────────────────────

class QueryRunnerInput(BaseModel):
    datasource: DatasourceAlias = Field(description="Which data source to query")
    sql: str = Field(description="SQL query to execute (read-only SELECT statements only)")
    limit: int = Field(default=500, description="Maximum rows to return (default 500, max 5000)")


@tool(args_schema=QueryRunnerInput)
def query_runner_tool(
    datasource: DatasourceAlias,
    sql: str,
    limit: int = 500,
) -> str:
    """Execute a read-only SQL query against a connected data warehouse and return results."""
    sql_upper = sql.strip().upper()
    if not sql_upper.startswith("SELECT") and not sql_upper.startswith("WITH"):
        return "Error: Only SELECT or WITH (CTE) queries are permitted."

    limit = min(limit, 5000)
    connector = _get_connector(datasource)
    try:
        df = connector.execute_query(sql, limit=limit)
        if df.empty:
            return "Query returned 0 rows."
        return (
            f"Query returned {len(df)} rows (limit: {limit}).\n\n"
            + df.to_markdown(index=False)
        )
    except Exception as e:
        log.error("query_runner.error", datasource=datasource, error=str(e))
        return f"Error executing query on {datasource}: {e}"


# ── Tool: SQL Generator ───────────────────────────────────────────────────────

class SqlGeneratorInput(BaseModel):
    datasource: DatasourceAlias = Field(description="Target data source dialect")
    intent: str = Field(description="Plain English description of what the SQL should do")
    table_context: str | None = Field(None, description="Relevant table/column names to use")


@tool(args_schema=SqlGeneratorInput)
def sql_generator_tool(
    datasource: DatasourceAlias,
    intent: str,
    table_context: str | None = None,
) -> str:
    """
    Generate a SQL query for the given intent and datasource dialect.
    This tool returns the SQL string — use query_runner_tool to execute it.
    """
    # This tool is intentionally thin — the LLM generates the SQL based on
    # the dialect hint. The real value is in the schema inspection step before.
    dialect_map = {
        "postgres": "PostgreSQL",
        "bigquery": "BigQuery Standard SQL",
        "redshift": "Amazon Redshift SQL",
        "athena": "AWS Athena (Presto/Trino) SQL",
        "duckdb": "DuckDB SQL",
    }
    dialect = dialect_map.get(datasource, "SQL")
    context_note = f"\nAvailable tables/columns:\n{table_context}" if table_context else ""
    return (
        f"Generate a {dialect} query for the following intent:\n"
        f"{intent}{context_note}\n\n"
        "Return ONLY the SQL, no explanation."
    )


# ── Tool: Data Quality Checker ────────────────────────────────────────────────

class DataQualityInput(BaseModel):
    datasource: DatasourceAlias = Field(description="Which data source to check")
    schema_name: str | None = Field(None, description="Schema name")
    table_name: str = Field(description="Table to run quality checks on")
    sample_limit: int = Field(default=10000, description="Max rows to sample for analysis")


@tool(args_schema=DataQualityInput)
def data_quality_tool(
    datasource: DatasourceAlias,
    table_name: str,
    schema_name: str | None = None,
    sample_limit: int = 10000,
) -> str:
    """Run data quality checks on a table: null rates, duplicate counts, value distributions."""
    connector = _get_connector(datasource)
    full_table = f"{schema_name}.{table_name}" if schema_name else table_name
    try:
        checks_sql = f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(*) - COUNT(*) FILTER (WHERE true) AS placeholder
        FROM {full_table}
        LIMIT {sample_limit}
        """
        df = connector.execute_query(
            f"SELECT * FROM {full_table} LIMIT {sample_limit}"
        )

        if df.empty:
            return f"Table {full_table} is empty."

        report_lines = [
            f"# Data Quality Report: {full_table}",
            f"**Sampled rows:** {len(df):,}",
            "",
            "## Null Analysis",
        ]

        for col in df.columns:
            null_count = df[col].isna().sum()
            null_pct = null_count / len(df) * 100
            if null_pct > 0:
                report_lines.append(f"- `{col}`: {null_count:,} nulls ({null_pct:.1f}%)")

        if all(df[c].isna().sum() == 0 for c in df.columns):
            report_lines.append("- No nulls found in any column.")

        dup_count = df.duplicated().sum()
        report_lines += [
            "",
            "## Duplicate Rows",
            f"- Exact duplicates: {dup_count:,} ({dup_count / len(df) * 100:.1f}%)",
            "",
            "## Column Summary",
        ]

        for col in df.columns:
            dtype = str(df[col].dtype)
            unique = df[col].nunique()
            report_lines.append(f"- `{col}` ({dtype}): {unique:,} unique values")

        return "\n".join(report_lines)

    except Exception as e:
        log.error("data_quality.error", datasource=datasource, table=table_name, error=str(e))
        return f"Error running data quality check on {full_table}: {e}"


# ── Tool: Data Profiler ───────────────────────────────────────────────────────

class DataProfilerInput(BaseModel):
    datasource: DatasourceAlias = Field(description="Which data source to profile")
    schema_name: str | None = Field(None, description="Schema name")
    table_name: str = Field(description="Table to profile")
    sample_rows: int = Field(default=5, description="Number of sample rows to include")


@tool(args_schema=DataProfilerInput)
def data_profiler_tool(
    datasource: DatasourceAlias,
    table_name: str,
    schema_name: str | None = None,
    sample_rows: int = 5,
) -> str:
    """Profile a dataset: show column types, cardinality, and sample rows."""
    connector = _get_connector(datasource)
    full_table = f"{schema_name}.{table_name}" if schema_name else table_name
    try:
        df = connector.execute_query(f"SELECT * FROM {full_table} LIMIT 1000")
        if df.empty:
            return f"Table {full_table} returned no rows."

        lines = [
            f"# Data Profile: {full_table}",
            f"**Columns:** {len(df.columns)} | **Sampled rows:** {len(df):,}",
            "",
            "## Schema & Cardinality",
        ]
        for col in df.columns:
            dtype = str(df[col].dtype)
            unique = df[col].nunique()
            lines.append(f"- `{col}` ({dtype}): {unique:,} unique values")

        lines += ["", f"## Sample Rows (first {sample_rows})", df.head(sample_rows).to_markdown(index=False)]
        return "\n".join(lines)
    except Exception as e:
        log.error("data_profiler.error", error=str(e))
        return f"Error profiling {full_table}: {e}"
