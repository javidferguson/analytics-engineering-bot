"""AWS Athena connector (via PyAthena)."""
from __future__ import annotations

import os

import pandas as pd
from pyathena import connect as athena_connect
from pyathena.pandas.cursor import PandasCursor


class AthenaConnector:
    def _get_cursor(self, pandas: bool = False):
        kwargs = dict(
            s3_staging_dir=os.environ["ATHENA_S3_STAGING_DIR"],
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-west-2"),
            schema_name=os.getenv("ATHENA_DATABASE", "prompt_product_data"),
        )
        if pandas:
            kwargs["cursor_class"] = PandasCursor
        return athena_connect(**kwargs).cursor()

    def list_tables(self, schema: str | None = None) -> str:
        schema = schema or os.getenv("ATHENA_DATABASE", "prompt_product_data")
        cursor = self._get_cursor()
        cursor.execute(f"SHOW TABLES IN `{schema}`")
        tables = [row[0] for row in cursor.fetchall()]
        lines = [f"Tables in Athena database `{schema}`:", ""]
        lines += [f"- {t}" for t in sorted(tables)]
        return "\n".join(lines)

    def describe_table(self, schema: str | None, table: str) -> str:
        schema = schema or os.getenv("ATHENA_DATABASE", "prompt_product_data")
        cursor = self._get_cursor()
        cursor.execute(f"DESCRIBE `{schema}`.`{table}`")
        rows = cursor.fetchall()
        lines = [f"# Athena Table: `{schema}.{table}`", "", "| Column | Type |", "|---|---|"]
        for row in rows:
            col_name = row[0].strip()
            col_type = row[1].strip() if len(row) > 1 else ""
            if col_name and not col_name.startswith("#"):
                lines.append(f"| {col_name} | {col_type} |")
        return "\n".join(lines)

    def execute_query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        cursor = self._get_cursor(pandas=True)
        safe_sql = f"SELECT * FROM ({sql}) LIMIT {limit}"
        return cursor.execute(safe_sql).as_pandas()
