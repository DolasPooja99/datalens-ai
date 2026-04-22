"""Tests for profile_data.profile_table."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.profile_data import profile_table


def test_profile_returns_success(db_path):
    result = profile_table("orders", db_path)
    assert result["success"] is True

def test_profile_row_count(db_path):
    result = profile_table("orders", db_path)
    assert result["row_count"] == 14

def test_profile_column_count(db_path):
    result = profile_table("orders", db_path)
    assert result["column_count"] == 9

def test_profile_detects_duplicates(db_path):
    result = profile_table("orders", db_path)
    assert result["duplicate_rows"] == 1

def test_profile_detects_nulls(db_path):
    result = profile_table("orders", db_path)
    # category has 1 null, status has 1 null, unit_price has 1 null, revenue has 1 null
    assert result["total_null_cells"] >= 4

def test_profile_numeric_stats_present(db_path):
    result = profile_table("orders", db_path)
    rev = result["columns"]["revenue"]
    assert "mean" in rev
    assert "std" in rev
    assert "min" in rev
    assert "max" in rev
    assert "q25" in rev
    assert "q75" in rev

def test_profile_numeric_stats_values(db_path):
    result = profile_table("orders", db_path)
    rev = result["columns"]["revenue"]
    assert rev["min"] > 0
    assert rev["max"] > rev["min"]
    assert rev["mean"] is not None

def test_profile_categorical_top_values(db_path):
    result = profile_table("orders", db_path)
    status = result["columns"]["status"]
    assert "top_values" in status
    assert isinstance(status["top_values"], dict)
    assert "completed" in status["top_values"]

def test_profile_null_pct_correct(db_path):
    result = profile_table("orders", db_path)
    # unit_price has 1 null out of 14 rows
    up = result["columns"]["unit_price"]
    assert up["null_count"] == 1
    assert up["null_pct"] == round(1 / 14 * 100, 2)

def test_profile_correlations_present(db_path):
    result = profile_table("orders", db_path)
    assert len(result["correlations"]) >= 2

def test_profile_correlation_self_is_one(db_path):
    result = profile_table("orders", db_path)
    corr = result["correlations"]
    assert corr["revenue"]["revenue"] == 1.0

def test_profile_correlation_symmetric(db_path):
    result = profile_table("orders", db_path)
    corr = result["correlations"]
    assert corr["revenue"]["quantity"] == corr["quantity"]["revenue"]

def test_profile_skewness_returned(db_path):
    result = profile_table("orders", db_path)
    rev = result["columns"]["revenue"]
    # skew may be None for tiny samples but key must exist
    assert "skew" in rev

def test_profile_invalid_table(db_path):
    result = profile_table("nonexistent_table", db_path)
    assert result["success"] is False
    assert "error" in result

def test_profile_tiny_table(db_path):
    result = profile_table("tiny", db_path)
    assert result["success"] is True
    assert result["row_count"] == 3
