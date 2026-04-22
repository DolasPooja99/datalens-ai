"""Tests for detect_outliers.detect_outliers."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.detect_outliers import detect_outliers


def test_detect_returns_success(db_path):
    result = detect_outliers("orders", db_path, method="iqr", save_outliers=False)
    assert result["success"] is True

def test_detect_total_rows(db_path):
    result = detect_outliers("orders", db_path, method="iqr", save_outliers=False)
    assert result["total_rows"] == 14

def test_detect_iqr_finds_outlier(db_path):
    # ORD013 has unit_price=9999 — should be flagged
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price"],
        method="iqr",
        save_outliers=False,
    )
    assert result["total_outlier_rows"] >= 1

def test_detect_zscore_finds_outlier(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price"],
        method="zscore",
        save_outliers=False,
    )
    assert result["total_outlier_rows"] >= 1

def test_detect_both_methods(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price", "revenue"],
        method="both",
        save_outliers=False,
    )
    assert result["success"] is True
    assert "unit_price" in result["column_results"]
    assert "revenue" in result["column_results"]

def test_detect_iqr_result_has_fences(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price"],
        method="iqr",
        save_outliers=False,
    )
    iqr_info = result["column_results"]["unit_price"]["iqr"]
    assert "lower_fence" in iqr_info
    assert "upper_fence" in iqr_info
    assert iqr_info["upper_fence"] > iqr_info["lower_fence"]

def test_detect_zscore_result_has_threshold(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["revenue"],
        method="zscore",
        save_outliers=False,
    )
    assert result["column_results"]["revenue"]["zscore"]["threshold"] == 3.0

def test_detect_saves_outlier_table(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price"],
        method="iqr",
        save_outliers=True,
    )
    assert result["outliers_saved_to"] is not None
    assert result["outliers_saved_to"] == "orders_outliers"

def test_detect_sample_outliers_returned(db_path):
    result = detect_outliers(
        "orders", db_path,
        columns=["unit_price"],
        method="iqr",
        save_outliers=False,
    )
    assert isinstance(result["sample_outliers"], list)

def test_detect_no_numeric_columns_error(db_path):
    result = detect_outliers("orders", db_path, columns=["order_id"], save_outliers=False)
    assert result["success"] is False

def test_detect_outlier_pct_in_range(db_path):
    result = detect_outliers("orders", db_path, method="iqr", save_outliers=False)
    assert 0.0 <= result["outlier_row_pct"] <= 100.0
