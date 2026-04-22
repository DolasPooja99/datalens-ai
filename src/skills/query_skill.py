from .base import Skill
from tools.query_db import run_query


class QuerySkill(Skill):
    name = "query_db"
    description = (
        "Write and execute a SQL query against the loaded database. "
        "Use this whenever the user asks for data, numbers, trends, or comparisons. "
        "Use ONLY the exact table and column names shown in the schema."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "Valid SQL using exact table/column names from the schema.",
            }
        },
        "required": ["sql"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return run_query(args["sql"], db_path)
