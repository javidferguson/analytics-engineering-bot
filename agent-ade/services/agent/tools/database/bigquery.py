"""Google BigQuery connector."""
from __future__ import annotations

import os

import pandas as pd
from google.cloud import bigquery


class BigQueryConnector:
    def __init__(self):
        key_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        if key_file and not os.path.exists(key_file):
            raise RuntimeError(
                f"BigQuery credentials file not found at '{key_file}'. "
                "Mount your GCP service account JSON at that path and ensure "
                "GOOGLE_APPLICATION_CREDENTIALS is set correctly in your .env."
            )
        self._project = os.environ.get("BIGQUERY_PROJECT_ID", "")
        if not self._project:
            raise RuntimeError(
                "BIGQUERY_PROJECT_ID is not set. Add it to your .env to use BigQuery."
            )
        self._client = bigquery.Client(project=self._project)

    def list_tables(self, schema: str | None = None) -> str:
        dataset_id = schema or os.getenv("BIGQUERY_DEFAULT_DATASET", "")
        if not dataset_id:
            datasets = list(self._client.list_datasets())
            return "Available datasets:\n" + "\n".join(f"- {d.dataset_id}" for d in datasets)

        tables = list(self._client.list_tables(dataset_id))
        lines = [f"Tables in dataset `{dataset_id}`:", ""]
        for t in tables:
            lines.append(f"- {t.table_id} ({t.table_type})")
        return "\n".join(lines)

    def describe_table(self, schema: str | None, table: str) -> str:
        dataset = schema or os.getenv("BIGQUERY_DEFAULT_DATASET", "")
        ref = self._client.get_table(f"{self._project}.{dataset}.{table}")
        lines = [
            f"# BigQuery Table: `{dataset}.{table}`",
            f"**Rows (approx):** {ref.num_rows:,}",
            "",
            "| Field | Type | Mode | Description |",
            "|---|---|---|---|",
        ]
        for field in ref.schema:
            lines.append(f"| {field.name} | {field.field_type} | {field.mode} | {field.description or ''} |")
        return "\n".join(lines)

    def execute_query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        safe_sql = f"SELECT * FROM ({sql}) LIMIT {limit}"
        job = self._client.query(safe_sql)
        return job.to_dataframe()
