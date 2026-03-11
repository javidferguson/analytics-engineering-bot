"""Amazon Redshift connector."""
from __future__ import annotations

import os

import pandas as pd
import redshift_connector


class RedshiftConnector:
    def _connect(self):
        return redshift_connector.connect(
            host=os.environ["REDSHIFT_HOST"],
            port=int(os.getenv("REDSHIFT_PORT", "5439")),
            database=os.environ["REDSHIFT_DB"],
            user=os.environ["REDSHIFT_USER"],
            password=os.environ["REDSHIFT_PASSWORD"],
            timeout=15,
        )

    def list_tables(self, schema: str | None = None) -> str:
        schema = schema or "public"
        sql = f"""
            SELECT table_name, table_type
            FROM information_schema.tables
            WHERE table_schema = '{schema}'
            ORDER BY table_name
        """
        df = self.execute_query(sql, limit=500)
        lines = [f"Tables in schema `{schema}`:", ""]
        for _, row in df.iterrows():
            lines.append(f"- {row['table_name']} ({row['table_type']})")
        return "\n".join(lines)

    def describe_table(self, schema: str | None, table: str) -> str:
        schema = schema or "public"
        sql = f"""
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = '{schema}' AND table_name = '{table}'
            ORDER BY ordinal_position
        """
        df = self.execute_query(sql, limit=500)
        lines = [f"# Redshift Table: `{schema}.{table}`", "", "| Column | Type | Nullable | Default |", "|---|---|---|---|"]
        for _, row in df.iterrows():
            lines.append(f"| {row['column_name']} | {row['data_type']} | {row['is_nullable']} | {row['column_default'] or ''} |")
        return "\n".join(lines)

    def execute_query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM ({sql}) __q LIMIT {limit}")
            cols = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            return pd.DataFrame(rows, columns=cols)
        finally:
            conn.close()
