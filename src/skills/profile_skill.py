from .base import Skill
from tools.profile_data import profile_table


class ProfileSkill(Skill):
    name = "profile_data"
    description = (
        "Profile a table: compute null %, distinct counts, mean/std/skew/kurtosis for "
        "numeric columns, top value frequencies for categorical columns, and a Pearson "
        "correlation matrix. Call when the user asks to 'explore', 'describe', 'profile', "
        "or 'summarise' the data, or before running ML."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "table": {"type": "string", "description": "Table name to profile."},
        },
        "required": ["table"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return profile_table(args["table"], db_path)
