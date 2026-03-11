"""DuckDB connector — supports local .duckdb files and in-memory databases."""
from __future__ import annotations

import os

import duckdb
import pandas as pd


class DuckDBConnector:
    def __init__(self):
        db_path = os.getenv("DUCKDB_PATH", ":memory:")
        # Open read-write so the file is created on first use if it doesn't exist.
        # Ad-hoc queries against uploaded files (read_csv, read_parquet) work with
        # any open connection — no persistent tables required.
        self._conn = duckdb.connect(db_path)

    def list_tables(self, schema: str | None = None) -> str:
        schema = schema or "main"
        result = self._conn.execute(
            "SELECT table_name, table_type FROM information_schema.tables "
            f"WHERE table_schema = '{schema}' ORDER BY table_name"
        ).fetchdf()
        if result.empty:
            return f"No tables found in schema `{schema}`."
        lines = [f"Tables in DuckDB schema `{schema}`:", ""]
        for _, row in result.iterrows():
            lines.append(f"- {row['table_name']} ({row['table_type']})")
        return "\n".join(lines)

    def describe_table(self, schema: str | None, table: str) -> str:
        schema = schema or "main"
        result = self._conn.execute(f"DESCRIBE {schema}.{table}").fetchdf()
        lines = [f"# DuckDB Table: `{schema}.{table}`", "", "| Column | Type | Nullable | Key |", "|---|---|---|---|"]
        for _, row in result.iterrows():
            lines.append(f"| {row['column_name']} | {row['column_type']} | {row.get('null', '')} | {row.get('key', '')} |")
        return "\n".join(lines)

    def execute_query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        safe_sql = f"SELECT * FROM ({sql}) LIMIT {limit}"
        return self._conn.execute(safe_sql).fetchdf()
