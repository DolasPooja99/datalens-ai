"""Tests for feature_select.select_features."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.feature_select import select_features


def test_select_returns_success(db_path):
    result = select_features("orders", "revenue", db_path)
    assert result["success"] is True

def test_select_target_not_in_results(db_path):
    result = select_features("orders", "revenue", db_path)
    features = [f["feature"] for f in result["top_features"]]
    assert "revenue" not in features

def test_select_returns_top_features(db_path):
    result = select_features("orders", "revenue", db_path, top_n=5)
    assert len(result["top_features"]) <= 5

def test_select_mi_scores_non_negative(db_path):
    result = select_features("orders", "revenue", db_path)
    for f in result["top_features"]:
        assert f["mutual_info_score"] >= 0

def test_select_sorted_by_mi_descending(db_path):
    result = select_features("orders", "revenue", db_path)
    scores = [f["mutual_info_score"] for f in result["top_features"]]
    assert scores == sorted(scores, reverse=True)

def test_select_pearson_for_numeric_target(db_path):
    result = select_features("orders", "revenue", db_path)
    # numeric features should have pearson correlation
    numeric_features = [
        f for f in result["top_features"]
        if f["pearson_correlation"] is not None
    ]
    assert len(numeric_features) > 0

def test_select_pearson_range(db_path):
    result = select_features("orders", "revenue", db_path)
    for f in result["top_features"]:
        if f["pearson_correlation"] is not None:
            assert -1.0 <= f["pearson_correlation"] <= 1.0

def test_select_categorical_target(db_path):
    result = select_features("orders", "status", db_path)
    assert result["success"] is True
    assert result["target_type"] == "categorical"

def test_select_numeric_target_type(db_path):
    result = select_features("orders", "revenue", db_path)
    assert result["target_type"] == "numeric"

def test_select_skips_high_cardinality_ids(db_path):
    result = select_features("orders", "revenue", db_path)
    features = [f["feature"] for f in result["top_features"]]
    # order_id and customer_id are near-unique strings — should be skipped
    assert "order_id" not in features

def test_select_recommended_are_significant(db_path):
    result = select_features("orders", "revenue", db_path)
    for feat_name in result["recommended"]:
        feat = next(f for f in result["top_features"] if f["feature"] == feat_name)
        assert feat["significant"] is True

def test_select_invalid_target(db_path):
    result = select_features("orders", "nonexistent_col", db_path)
    assert result["success"] is False

def test_select_sample_rows_reported(db_path):
    result = select_features("orders", "revenue", db_path)
    assert "sample_rows_used" in result
    assert result["sample_rows_used"] > 0
