"""Tests for run_ml.train_model — model training and validation errors."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.run_ml import train_model


# ── Regression — success cases ────────────────────────────────────────────────

def test_linear_regression_succeeds(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert result["success"] is True

def test_linear_regression_metrics(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert "r2_score" in result["metrics"]
    assert "rmse" in result["metrics"]
    assert "mae" in result["metrics"]

def test_random_forest_regressor_succeeds(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price", "discount"],
        model_type="random_forest_regressor",
        db_path=db_path,
    )
    assert result["success"] is True

def test_regression_feature_importances(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="random_forest_regressor",
        db_path=db_path,
    )
    assert len(result["feature_importances"]) > 0
    assert "importance" in result["feature_importances"][0]

def test_regression_train_test_split(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
        test_size=0.3,
    )
    total = result["train_samples"] + result["test_samples"]
    assert total > 0

def test_regression_model_saved(db_path, tmp_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert result["model_saved_as"] is not None
    assert os.path.exists(result["model_path"])


# ── Classification — success cases ───────────────────────────────────────────

def test_logistic_regression_succeeds(db_path):
    result = train_model(
        table="orders",
        target_col="status",
        feature_cols=["quantity", "unit_price"],
        model_type="logistic_regression",
        db_path=db_path,
    )
    assert result["success"] is True

def test_logistic_regression_metrics(db_path):
    result = train_model(
        table="orders",
        target_col="status",
        feature_cols=["quantity", "unit_price"],
        model_type="logistic_regression",
        db_path=db_path,
    )
    assert "accuracy" in result["metrics"]
    assert "f1_weighted" in result["metrics"]

def test_random_forest_classifier_succeeds(db_path):
    result = train_model(
        table="orders",
        target_col="category",
        feature_cols=["quantity", "unit_price", "discount"],
        model_type="random_forest_classifier",
        db_path=db_path,
    )
    assert result["success"] is True

def test_classifier_classes_returned(db_path):
    result = train_model(
        table="orders",
        target_col="status",
        feature_cols=["quantity", "unit_price"],
        model_type="logistic_regression",
        db_path=db_path,
    )
    assert result["classes"] is not None
    assert len(result["classes"]) >= 2


# ── Validation errors ─────────────────────────────────────────────────────────

def test_regression_on_string_target_errors(db_path):
    result = train_model(
        table="orders",
        target_col="order_id",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert result["success"] is False
    assert "numeric" in result["error"].lower() or "text" in result["error"].lower()

def test_classifier_on_continuous_target_errors(db_path):
    # revenue has many unique numeric values — should be rejected for classification
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="logistic_regression",
        db_path=db_path,
    )
    assert result["success"] is False
    assert "continuous" in result["error"].lower() or "numeric" in result["error"].lower()

def test_invalid_model_type_errors(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity"],
        model_type="gradient_boosting",
        db_path=db_path,
    )
    assert result["success"] is False

def test_missing_feature_column_errors(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "nonexistent_col"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert result["success"] is False

def test_r2_score_is_float(db_path):
    result = train_model(
        table="orders",
        target_col="revenue",
        feature_cols=["quantity", "unit_price"],
        model_type="linear_regression",
        db_path=db_path,
    )
    assert isinstance(result["metrics"]["r2_score"], float)

def test_accuracy_between_zero_and_one(db_path):
    result = train_model(
        table="orders",
        target_col="status",
        feature_cols=["quantity", "unit_price"],
        model_type="logistic_regression",
        db_path=db_path,
    )
    acc = result["metrics"]["accuracy"]
    assert 0.0 <= acc <= 1.0
