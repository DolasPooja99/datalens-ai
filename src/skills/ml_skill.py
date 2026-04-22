from .base import Skill
from tools.run_ml import train_model


class MLSkill(Skill):
    name = "run_ml"
    description = (
        "Train and evaluate an ML model. "
        "Supported: linear_regression, random_forest_regressor, "
        "logistic_regression, random_forest_classifier. "
        "Always call select_features first if the user has not specified feature_cols. "
        "Returns metrics (R2, RMSE for regression; accuracy, F1 for classification) "
        "and feature importances."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "table":      {"type": "string"},
            "target_col": {"type": "string"},
            "feature_cols": {
                "type": "array",
                "items": {"type": "string"},
            },
            "model_type": {
                "type": "string",
                "enum": [
                    "linear_regression",
                    "random_forest_regressor",
                    "logistic_regression",
                    "random_forest_classifier",
                ],
            },
            "model_name": {
                "type": "string",
                "description": "Optional filename stem for the saved model.",
            },
            "test_size": {
                "type": "number",
                "description": "Test fraction (default 0.2).",
            },
        },
        "required": ["table", "target_col", "feature_cols", "model_type"],
    }

    def execute(self, args: dict, db_path: str) -> dict:
        return train_model(db_path=db_path, **args)
