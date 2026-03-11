"""PostgreSQL connector (data warehouse — NOT the memory database)."""
from __future__ import annotations

import os

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import inspect, text


class PostgresConnector:
    def __init__(self):
        host = os.environ["DW_POSTGRES_HOST"]
        port = os.getenv("DW_POSTGRES_PORT", "5432")
        db = os.environ["DW_POSTGRES_DB"]
        user = os.environ["DW_POSTGRES_USER"]
        password = os.environ["DW_POSTGRES_PASSWORD"]

        self._url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"
        self._engine = sa.create_engine(
            self._url,
            pool_pre_ping=True,
            pool_size=2,
            max_overflow=2,
            connect_args={"connect_timeout": 10},
        )

    def list_tables(self, schema: str | None = None) -> str:
        inspector = inspect(self._engine)
        schema = schema or "public"
        tables = inspector.get_table_names(schema=schema)
        lines = [f"Tables in schema `{schema}`:", ""]
        for t in sorted(tables):
            cols = inspector.get_columns(t, schema=schema)
            col_summary = ", ".join(f"{c['name']} ({c['type']})" for c in cols[:5])
            lines.append(f"- **{t}**: {col_summary}{'...' if len(cols) > 5 else ''}")
        return "\n".join(lines) if tables else f"No tables found in schema `{schema}`."

    def describe_table(self, schema: str | None, table: str) -> str:
        inspector = inspect(self._engine)
        schema = schema or "public"
        columns = inspector.get_columns(table, schema=schema)
        pks = [pk["name"] for pk in inspector.get_pk_constraint(table, schema=schema).get("constrained_columns", [])]
        lines = [f"# Table: `{schema}.{table}`", "", "| Column | Type | Nullable | PK |", "|---|---|---|---|"]
        for col in columns:
            pk = "Yes" if col["name"] in pks else ""
            nullable = "Yes" if col.get("nullable", True) else "No"
            lines.append(f"| {col['name']} | {col['type']} | {nullable} | {pk} |")
        return "\n".join(lines)

    def execute_query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        wrapped = f"SELECT * FROM ({sql}) __q LIMIT {limit}"
        with self._engine.connect() as conn:
            return pd.read_sql(text(wrapped), conn)
