"""Tests for clean_data.clean_table."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.clean_data import clean_table


def test_clean_returns_success(db_path):
    result = clean_table("orders", db_path)
    assert result["success"] is True

def test_clean_removes_duplicates(db_path):
    result = clean_table("orders", db_path, drop_duplicates=True)
    assert result["rows_removed"] >= 1
    assert result["cleaned_rows"] < result["original_rows"]

def test_clean_no_dedup(db_path):
    result = clean_table("orders", db_path, drop_duplicates=False)
    # Without dedup, rows_removed should only reflect null drops (if fill=drop) or 0
    assert result["success"] is True

def test_clean_fill_numeric_mean(db_path):
    result = clean_table(
        "orders", db_path,
        fill_numeric="mean",
        drop_duplicates=False,
        output_table="orders_clean_mean",
    )
    assert result["success"] is True
    assert result["remaining_null_cells"] < result["original_null_cells"]

def test_clean_fill_numeric_median(db_path):
    result = clean_table(
        "orders", db_path,
        fill_numeric="median",
        drop_duplicates=False,
        output_table="orders_clean_median",
    )
    assert result["success"] is True

def test_clean_fill_numeric_zero(db_path):
    result = clean_table(
        "orders", db_path,
        fill_numeric="zero",
        drop_duplicates=False,
        output_table="orders_clean_zero",
    )
    assert result["success"] is True

def test_clean_fill_categorical_mode(db_path):
    result = clean_table(
        "orders", db_path,
        fill_categorical="mode",
        drop_duplicates=False,
        output_table="orders_clean_mode",
    )
    assert result["success"] is True

def test_clean_fill_categorical_unknown(db_path):
    result = clean_table(
        "orders", db_path,
        fill_categorical="unknown",
        drop_duplicates=False,
        output_table="orders_clean_unknown",
    )
    assert result["success"] is True

def test_clean_output_table_name(db_path):
    result = clean_table("orders", db_path, output_table="my_cleaned_orders")
    assert result["output_table"] == "my_cleaned_orders"

def test_clean_default_output_table_name(db_path):
    result = clean_table("orders", db_path)
    assert result["output_table"] == "orders_cleaned"

def test_clean_changes_reported(db_path):
    result = clean_table("orders", db_path)
    assert isinstance(result["changes"], list)
    assert len(result["changes"]) > 0

def test_clean_original_rows_correct(db_path):
    result = clean_table("orders", db_path)
    assert result["original_rows"] == 14

def test_clean_tiny_table_already_clean(db_path):
    result = clean_table("tiny", db_path)
    assert result["success"] is True
    assert result["remaining_null_cells"] == 0
