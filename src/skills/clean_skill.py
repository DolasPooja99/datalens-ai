from .base import Skill
from tools.clean_data import clean_table


class CleanSkill(Skill):
    name = "clean_data"
    description = (
        "Clean a table: remove duplicates, impute nulls (mean/median/mode/zero/unknown), "
        "and attempt type coercion. Writes result as <table>_cleaned. "
        "Call when the user asks to 'clean', 'fix', or 'preprocess' data, or before ML."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "table": {"type": "string"},
            "fill_numeric": {
                "type": "string",
                "enum": ["mean", "median", "zero", "drop"],
                "description": "Strategy for numeric nulls.",
            },
            "fill_categorical": {
                "type": "string",
                "enum": ["mode", "unknown", "drop"],
                "description": "Strategy for categorical nulls.",
            },
            "drop_duplicates": {"type": "boolean"},
            "output_table": {
                "type": "string",
                "description": "Name for cleaned table (default: <table>_cleaned).",
            },
        },
        "required": ["table"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return clean_table(db_path=db_path, **args)
