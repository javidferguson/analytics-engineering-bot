"""
PDF report generator using WeasyPrint + Jinja2.
Produces styled, downloadable PDF reports from data and a title.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio
import structlog
from jinja2 import Environment, DictLoader
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from weasyprint import HTML

log = structlog.get_logger(__name__)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

PDF_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  @import url('data:text/css,');
  body { font-family: 'Helvetica Neue', Arial, sans-serif; margin: 40px; color: #1a1a2e; }
  h1 { color: #16213e; font-size: 28px; border-bottom: 3px solid #0f3460; padding-bottom: 10px; }
  h2 { color: #0f3460; font-size: 18px; margin-top: 30px; }
  .meta { color: #555; font-size: 13px; margin-bottom: 20px; }
  .summary { background: #f0f4ff; border-left: 4px solid #0f3460; padding: 15px 20px; margin: 20px 0; border-radius: 4px; }
  table { width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 13px; }
  th { background: #0f3460; color: white; padding: 10px 12px; text-align: left; }
  td { padding: 8px 12px; border-bottom: 1px solid #e0e0e0; }
  tr:nth-child(even) td { background: #f8f9ff; }
  .chart-img { width: 100%; max-width: 700px; margin: 20px 0; }
  .footer { margin-top: 40px; font-size: 11px; color: #999; border-top: 1px solid #ddd; padding-top: 10px; }
</style>
</head>
<body>
  <h1>{{ title }}</h1>
  <div class="meta">Generated: {{ generated_at }} | Rows: {{ row_count }}</div>

  {% if summary %}
  <div class="summary">
    <strong>Summary:</strong> {{ summary }}
  </div>
  {% endif %}

  {% if chart_src %}
  <h2>Visualization</h2>
  <img class="chart-img" src="data:image/png;base64,{{ chart_src }}" />
  {% endif %}

  <h2>Data</h2>
  {{ table_html | safe }}

  <div class="footer">ONA Data Engineering Agent &bull; Confidential</div>
</body>
</html>
"""


class PdfGeneratorInput(BaseModel):
    title: str = Field(description="Report title")
    data_json: str = Field(description="JSON array of objects representing the data table")
    summary: str | None = Field(None, description="Executive summary paragraph")
    chart_type: str | None = Field(
        None,
        description="Optional chart type: 'bar', 'line', 'scatter', 'pie'. Leave empty for table only."
    )
    x_column: str | None = Field(None, description="Column to use as X axis (required if chart_type is set)")
    y_column: str | None = Field(None, description="Column to use as Y axis (required if chart_type is set)")


@tool(args_schema=PdfGeneratorInput)
def pdf_generator_tool(
    title: str,
    data_json: str,
    summary: str | None = None,
    chart_type: str | None = None,
    x_column: str | None = None,
    y_column: str | None = None,
) -> str:
    """Generate a professionally styled PDF report from data. Returns the download path."""
    try:
        data = json.loads(json.dumps(data_json))
        df = pd.DataFrame(data)
    except Exception as e:
        return f"Error parsing data_json: {e}"

    chart_b64 = None
    if chart_type and x_column and y_column:
        try:
            import base64

            chart_funcs = {
                "bar": px.bar,
                "line": px.line,
                "scatter": px.scatter,
                "pie": px.pie,
            }
            fig_fn = chart_funcs.get(chart_type, px.bar)

            if chart_type == "pie":
                fig = fig_fn(df, names=x_column, values=y_column, title=title)
            else:
                fig = fig_fn(df, x=x_column, y=y_column, title=title)

            fig.update_layout(template="plotly_white", font=dict(family="Helvetica Neue"))
            img_bytes = pio.to_image(fig, format="png", width=900, height=450, scale=2)
            chart_b64 = base64.b64encode(img_bytes).decode()
        except Exception as e:
            log.warning("pdf.chart_error", error=str(e))

    table_html = df.to_html(
        index=False,
        border=0,
        classes="data-table",
        max_rows=200,
    )

    env = Environment(loader=DictLoader({"report": PDF_TEMPLATE}))
    tmpl = env.get_template("report")
    html_content = tmpl.render(
        title=title,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
        row_count=f"{len(df):,}",
        summary=summary,
        table_html=table_html,
        chart_src=chart_b64,
    )

    filename = f"report_{uuid.uuid4().hex[:8]}.pdf"
    output_path = ARTIFACTS_DIR / filename

    HTML(string=html_content).write_pdf(str(output_path))
    log.info("pdf.generated", path=str(output_path))

    return (
        f"PDF report generated successfully!\n"
        f"- **File**: {filename}\n"
        f"- **Rows**: {len(df):,}\n\n"
        f"[ARTIFACT:pdf|{output_path}]"
    )
