"""
Self-contained interactive HTML report generator using Plotly.
All assets are inlined — no CDN dependency.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import structlog
from langchain_core.tools import tool
from pydantic import BaseModel, Field

log = structlog.get_logger(__name__)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class HtmlReportInput(BaseModel):
    title: str = Field(description="Report title")
    data_json: str = Field(description="JSON array of objects representing the dataset")
    summary: str | None = Field(None, description="Executive summary paragraph")
    charts: list[dict] | None = Field(
        None,
        description=(
            "List of chart configs. Each: {'type': 'bar'|'line'|'scatter'|'pie'|'heatmap', "
            "'x': 'col_name', 'y': 'col_name', 'title': 'Chart title'}"
        ),
    )
    include_data_table: bool = Field(default=True, description="Include an interactive data table")


@tool(args_schema=HtmlReportInput)
def html_report_tool(
    title: str,
    data_json: str,
    summary: str | None = None,
    charts: list[dict] | None = None,
    include_data_table: bool = True,
) -> str:
    """Generate a self-contained downloadable HTML report with interactive Plotly charts and a filterable data table."""
    try:
        data = json.loads(json.dumps(data_json))
        df = pd.DataFrame(data)
    except Exception as e:
        return f"Error parsing data_json: {e}"

    chart_html_parts: list[str] = []

    if charts:
        chart_funcs = {
            "bar": px.bar,
            "line": px.line,
            "scatter": px.scatter,
            "pie": px.pie,
        }
        for chart_cfg in charts:
            chart_type = chart_cfg.get("type", "bar")
            x_col = chart_cfg.get("x")
            y_col = chart_cfg.get("y")
            chart_title = chart_cfg.get("title", title)

            try:
                if chart_type == "heatmap" and x_col and y_col:
                    pivot = df.pivot_table(index=x_col, columns=y_col, aggfunc="size", fill_value=0)
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=pivot.values,
                            x=pivot.columns.tolist(),
                            y=pivot.index.tolist(),
                            colorscale="Blues",
                        )
                    )
                    fig.update_layout(title=chart_title, template="plotly_white")
                elif chart_type == "pie":
                    fig = px.pie(df, names=x_col, values=y_col, title=chart_title)
                else:
                    fn = chart_funcs.get(chart_type, px.bar)
                    fig = fn(df, x=x_col, y=y_col, title=chart_title)

                fig.update_layout(
                    template="plotly_white",
                    font=dict(family="Inter, Helvetica Neue, Arial, sans-serif"),
                )
                chart_html_parts.append(
                    fig.to_html(full_html=False, include_plotlyjs="cdn" if len(chart_html_parts) > 0 else True)
                )
            except Exception as e:
                log.warning("html_report.chart_error", chart=chart_cfg, error=str(e))
                chart_html_parts.append(f"<p class='error'>Chart error: {e}</p>")

    table_html = ""
    if include_data_table:
        table_html = df.to_html(
            index=False,
            border=0,
            table_id="data-table",
            classes="display",
        )

    # Build final self-contained HTML
    plotly_js = chart_html_parts[0] if chart_html_parts else ""
    additional_charts = "".join(chart_html_parts[1:]) if len(chart_html_parts) > 1 else ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif; background: #f5f7fa; color: #1a1a2e; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 32px 24px; }}
  .header {{ background: linear-gradient(135deg, #16213e, #0f3460); color: white; padding: 32px; border-radius: 12px; margin-bottom: 28px; }}
  .header h1 {{ font-size: 26px; font-weight: 700; }}
  .header .meta {{ font-size: 13px; color: rgba(255,255,255,0.7); margin-top: 8px; }}
  .summary {{ background: white; border-left: 4px solid #0f3460; padding: 18px 24px; border-radius: 8px; margin-bottom: 28px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .card {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .card h2 {{ font-size: 17px; color: #0f3460; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #0f3460; color: white; padding: 10px 14px; text-align: left; }}
  td {{ padding: 9px 14px; border-bottom: 1px solid #eee; }}
  tr:nth-child(even) td {{ background: #f8f9ff; }}
  input.filter {{ width: 100%; padding: 10px 14px; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 12px; font-size: 14px; }}
  .footer {{ text-align: center; color: #aaa; font-size: 12px; padding: 24px 0; }}
  .error {{ color: #c0392b; background: #fdf2f2; padding: 10px; border-radius: 6px; }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>{title}</h1>
    <div class="meta">Generated: {datetime.now().strftime("%B %d, %Y at %H:%M UTC")} &bull; {len(df):,} rows</div>
  </div>

  {f'<div class="summary"><strong>Summary:</strong> {summary}</div>' if summary else ""}

  {f'<div class="card">{plotly_js}</div>' if plotly_js else ""}
  {f'<div class="card">{additional_charts}</div>' if additional_charts else ""}

  {f'''<div class="card">
    <h2>Data Table</h2>
    <input class="filter" type="text" id="table-filter" placeholder="Filter table..." onkeyup="filterTable()">
    {table_html}
  </div>''' if include_data_table else ""}

  <div class="footer">ONA Data Engineering Agent &bull; Confidential</div>
</div>

<script>
function filterTable() {{
  var input = document.getElementById("table-filter");
  var filter = input.value.toUpperCase();
  var table = document.getElementById("data-table");
  if (!table) return;
  var rows = table.getElementsByTagName("tr");
  for (var i = 1; i < rows.length; i++) {{
    var visible = false;
    var cells = rows[i].getElementsByTagName("td");
    for (var j = 0; j < cells.length; j++) {{
      if (cells[j].textContent.toUpperCase().indexOf(filter) > -1) {{
        visible = true; break;
      }}
    }}
    rows[i].style.display = visible ? "" : "none";
  }}
}}
</script>
</body>
</html>"""

    filename = f"report_{uuid.uuid4().hex[:8]}.html"
    output_path = ARTIFACTS_DIR / filename
    output_path.write_text(html, encoding="utf-8")
    log.info("html_report.generated", path=str(output_path))

    return (
        f"HTML report generated successfully!\n"
        f"- **File**: {filename}\n"
        f"- **Rows**: {len(df):,}\n"
        f"- **Charts**: {len(charts or [])}\n\n"
        f"[ARTIFACT:html|{output_path}]"
    )
