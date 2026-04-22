from .base import Skill
from tools.create_chart import create_chart


class ChartSkill(Skill):
    name = "create_chart"
    description = (
        "Generate a Plotly chart from query result rows. "
        "Call after query_db when the user asks for a chart or when a visual would help."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Row data from query_db.",
            },
            "chart_type": {
                "type": "string",
                "enum": ["bar", "line", "pie", "scatter", "area", "histogram"],
            },
            "x_col":    {"type": "string"},
            "y_col":    {"type": "string"},
            "title":    {"type": "string"},
            "color_col": {"type": "string"},
            "filename": {"type": "string"},
        },
        "required": ["rows", "chart_type", "x_col", "y_col", "title"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return create_chart(**args)
