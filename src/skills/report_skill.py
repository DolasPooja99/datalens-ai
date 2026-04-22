from .base import Skill
from tools.export_report import export_report


class ReportSkill(Skill):
    name = "export_report"
    description = "Compile a PDF report. Call when the user asks for a report or export."
    input_schema = {
        "type": "object",
        "properties": {
            "title":    {"type": "string"},
            "question": {"type": "string"},
            "summary":  {"type": "string"},
            "sql":      {"type": "string"},
            "rows":     {"type": "array", "items": {"type": "object"}},
            "filename": {"type": "string"},
        },
        "required": ["title", "question", "summary", "sql", "rows"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return export_report(**args)
