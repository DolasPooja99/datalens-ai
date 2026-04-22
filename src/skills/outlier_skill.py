from .base import Skill
from tools.detect_outliers import detect_outliers


class OutlierSkill(Skill):
    name = "detect_outliers"
    description = (
        "Detect outliers in numeric columns using IQR or Z-score. "
        "Call when the user asks about outliers, anomalies, or unusual values. "
        "Saves flagged rows to <table>_outliers."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "table": {"type": "string"},
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Columns to check (default: all numeric).",
            },
            "method": {
                "type": "string",
                "enum": ["iqr", "zscore", "both"],
            },
            "iqr_multiplier": {
                "type": "number",
                "description": "IQR fence multiplier (default 1.5).",
            },
            "zscore_threshold": {
                "type": "number",
                "description": "Z-score cutoff (default 3.0).",
            },
        },
        "required": ["table"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return detect_outliers(db_path=db_path, **args)
