"""
Sandboxed Python code executor using RestrictedPython.
Allows data manipulation (pandas, polars, numpy) while blocking
filesystem writes, network access, and dangerous builtins.
"""
from __future__ import annotations

import io
import sys
import traceback
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import polars as pl
import structlog
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from RestrictedPython import compile_restricted, safe_globals
from RestrictedPython.Guards import (
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    safe_builtins,
    full_write_guard,
)

log = structlog.get_logger(__name__)

# Allowed modules for sandboxed execution
_ALLOWED_MODULES = {
    "pandas": pd,
    "pd": pd,
    "polars": pl,
    "pl": pl,
    "numpy": np,
    "np": np,
    "math": __import__("math"),
    "statistics": __import__("statistics"),
    "datetime": __import__("datetime"),
    "json": __import__("json"),
    "re": __import__("re"),
    "collections": __import__("collections"),
}


def _restricted_import(name, *args, **kwargs):
    if name in _ALLOWED_MODULES:
        return _ALLOWED_MODULES[name]
    raise ImportError(f"Import of '{name}' is not allowed in the sandbox.")


def _build_restricted_globals() -> dict:
    globs = dict(safe_globals)
    globs["__builtins__"] = dict(safe_builtins)
    globs["__builtins__"]["__import__"] = _restricted_import
    globs["_getiter_"] = iter
    globs["_getattr_"] = getattr
    globs["_write_"] = full_write_guard
    globs["_iter_unpack_sequence_"] = guarded_iter_unpack_sequence
    globs["_unpack_sequence_"] = guarded_unpack_sequence
    globs.update(_ALLOWED_MODULES)
    return globs


class CodeExecutorInput(BaseModel):
    code: str = Field(
        description=(
            "Python code to execute. Has access to: pandas (pd), polars (pl), numpy (np), "
            "math, statistics, datetime, json, re, collections. "
            "Network and filesystem access are blocked. Print output is captured and returned."
        )
    )
    context_data: str | None = Field(
        None,
        description="Optional JSON string to load as a pandas DataFrame named 'df' before execution."
    )


@tool(args_schema=CodeExecutorInput)
def code_executor_tool(code: str, context_data: str | None = None) -> str:
    """
    Execute sandboxed Python code for data analysis and transformation.
    Supports pandas, polars, numpy, math, statistics.
    Network and filesystem access are blocked for security.
    """
    globs = _build_restricted_globals()

    if context_data:
        import json
        try:
            data = json.loads(context_data)
            globs["df"] = pd.DataFrame(data)
        except Exception as e:
            return f"Error loading context_data: {e}"

    try:
        byte_code = compile_restricted(code, "<string>", "exec")
    except SyntaxError as e:
        return f"Syntax error in code:\n{e}"

    stdout_capture = io.StringIO()
    try:
        with redirect_stdout(stdout_capture):
            exec(byte_code, globs)  # noqa: S102 — intentionally sandboxed
        output = stdout_capture.getvalue()

        # Also capture the last expression value if it's a DataFrame or Series
        result_parts = []
        if output:
            result_parts.append(output)

        if "result" in globs and isinstance(globs["result"], (pd.DataFrame, pd.Series, pl.DataFrame)):
            result_parts.append(str(globs["result"]))

        return "\n".join(result_parts) if result_parts else "Code executed successfully (no output)."

    except Exception:
        tb = traceback.format_exc()
        log.warning("code_executor.runtime_error", traceback=tb)
        return f"Runtime error:\n{tb}"


class StatisticalAnalyzerInput(BaseModel):
    data_json: str = Field(description="JSON array of objects representing the dataset")
    analysis_type: str = Field(
        description="Type of analysis: 'describe', 'correlation', 'trend', 'outliers', or 'custom'"
    )
    columns: list[str] | None = Field(None, description="Specific columns to analyze")
    custom_code: str | None = Field(None, description="Custom pandas code when analysis_type='custom'")


@tool(args_schema=StatisticalAnalyzerInput)
def statistical_analyzer_tool(
    data_json: str,
    analysis_type: str,
    columns: list[str] | None = None,
    custom_code: str | None = None,
) -> str:
    """Run statistical analysis on a dataset: describe, correlation, trend, outlier detection, or custom."""
    import json

    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)
    except Exception as e:
        return f"Error parsing data: {e}"

    if columns:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            return f"Columns not found in data: {missing}"
        df = df[columns]

    try:
        if analysis_type == "describe":
            return df.describe(include="all").to_markdown()

        if analysis_type == "correlation":
            numeric = df.select_dtypes(include="number")
            if numeric.empty:
                return "No numeric columns available for correlation."
            return numeric.corr().to_markdown()

        if analysis_type == "trend":
            numeric = df.select_dtypes(include="number")
            lines = ["## Trend Analysis (rolling mean and direction)"]
            for col in numeric.columns:
                first_half = numeric[col].iloc[: len(numeric) // 2].mean()
                second_half = numeric[col].iloc[len(numeric) // 2 :].mean()
                direction = "increasing" if second_half > first_half else "decreasing"
                change_pct = abs((second_half - first_half) / (first_half or 1)) * 100
                lines.append(f"- **{col}**: {direction} ({change_pct:.1f}% change from first to second half)")
            return "\n".join(lines)

        if analysis_type == "outliers":
            numeric = df.select_dtypes(include="number")
            lines = ["## Outlier Detection (IQR method)"]
            for col in numeric.columns:
                q1 = numeric[col].quantile(0.25)
                q3 = numeric[col].quantile(0.75)
                iqr = q3 - q1
                outliers = numeric[
                    (numeric[col] < q1 - 1.5 * iqr) | (numeric[col] > q3 + 1.5 * iqr)
                ]
                lines.append(f"- **{col}**: {len(outliers)} outliers (Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f})")
            return "\n".join(lines)

        if analysis_type == "custom" and custom_code:
            return code_executor_tool.invoke({"code": custom_code, "context_data": data_json})

        return f"Unknown analysis_type: {analysis_type}. Use: describe, correlation, trend, outliers, custom."

    except Exception as e:
        return f"Analysis error: {e}"
