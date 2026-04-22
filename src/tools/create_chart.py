"""
create_chart — Generates Plotly charts from query results.
Claude specifies chart type, x/y columns, and title.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import json
from typing import Optional

CHART_DIR = Path(__file__).parent.parent.parent / "reports"
CHART_DIR.mkdir(exist_ok=True)

SUPPORTED_TYPES = ["bar", "line", "pie", "scatter", "area", "histogram"]


def create_chart(
    rows: list[dict],
    chart_type: str,
    x_col: str,
    y_col: str,
    title: str,
    color_col: Optional[str] = None,
    filename: str = "chart",
) -> dict:
    """
    Build a Plotly chart from row data.

    Args:
        rows:       list of dicts (query result rows)
        chart_type: one of bar | line | pie | scatter | area | histogram
        x_col:      column for x-axis (or 'names' for pie)
        y_col:      column for y-axis (or 'values' for pie)
        title:      chart title
        color_col:  optional column to use for color grouping
        filename:   base filename (no extension) for the saved HTML

    Returns:
        {"success": bool, "path": str, "chart_type": str, "error": str | None}
    """
    try:
        df = pd.DataFrame(rows)
        if df.empty:
            return {"success": False, "path": None, "chart_type": chart_type, "error": "No data to chart."}

        chart_type = chart_type.lower()
        kwargs = dict(title=title, template="plotly_white")

        if chart_type == "bar":
            fig = px.bar(df, x=x_col, y=y_col, color=color_col, **kwargs)
        elif chart_type == "line":
            fig = px.line(df, x=x_col, y=y_col, color=color_col, **kwargs)
        elif chart_type == "area":
            fig = px.area(df, x=x_col, y=y_col, color=color_col, **kwargs)
        elif chart_type == "pie":
            fig = px.pie(df, names=x_col, values=y_col, **kwargs)
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x_col, y=y_col, color=color_col, **kwargs)
        elif chart_type == "histogram":
            fig = px.histogram(df, x=x_col, color=color_col, **kwargs)
        else:
            return {"success": False, "path": None, "chart_type": chart_type,
                    "error": f"Unsupported chart type '{chart_type}'. Use one of: {SUPPORTED_TYPES}"}

        out_path = CHART_DIR / f"{filename}.html"
        fig.write_html(str(out_path))

        # Also return the JSON spec so Streamlit can render inline without a file read
        fig_json = fig.to_json()

        return {
            "success": True,
            "path": str(out_path),
            "chart_type": chart_type,
            "fig_json": fig_json,
            "error": None,
        }
    except Exception as e:
        return {"success": False, "path": None, "chart_type": chart_type, "error": str(e)}
