from .base import Skill
from tools.feature_select import select_features


class FeatureSkill(Skill):
    name = "select_features"
    description = (
        "Rank features by predictive importance for a target column using mutual information "
        "and Pearson correlation. Call when the user asks which features matter, "
        "or before run_ml if feature columns have not been specified."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "table":      {"type": "string"},
            "target_col": {"type": "string", "description": "Column to predict."},
            "top_n":      {"type": "integer", "description": "Number of top features to return (default 10)."},
        },
        "required": ["table", "target_col"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return select_features(db_path=db_path, **args)
