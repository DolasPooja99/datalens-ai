"""Tests for tools/create_chart.py"""

import pytest
import json
import os

from tools.create_chart import create_chart, SUPPORTED_TYPES


SAMPLE_ROWS = [
    {"category": "Electronics", "total_revenue": 2697.95},
    {"category": "Clothing",    "total_revenue": 249.96},
    {"category": "Food",        "total_revenue": 159.85},
]

SCATTER_ROWS = [
    {"quantity": 1, "revenue": 599.98},
    {"quantity": 2, "revenue": 49.99},
    {"quantity": 3, "revenue": 999.00},
    {"quantity": 4, "revenue": 50.00},
    {"quantity": 5, "revenue": 499.00},
]


# ── Success paths ─────────────────────────────────────────────────────────────

def test_bar_chart_success():
    result = create_chart(SAMPLE_ROWS, "bar", "category", "total_revenue", "Revenue by Category")
    assert result["success"] is True
    assert result["error"] is None
    assert result["chart_type"] == "bar"
    assert result["fig_json"] is not None
    assert result["path"] is not None


def test_line_chart_success():
    rows = [{"month": "Jan", "revenue": 100}, {"month": "Feb", "revenue": 150}]
    result = create_chart(rows, "line", "month", "revenue", "Monthly Revenue")
    assert result["success"] is True
    assert result["chart_type"] == "line"


def test_pie_chart_success():
    result = create_chart(SAMPLE_ROWS, "pie", "category", "total_revenue", "Revenue Share")
    assert result["success"] is True
    assert result["chart_type"] == "pie"


def test_scatter_chart_success():
    result = create_chart(SCATTER_ROWS, "scatter", "quantity", "revenue", "Qty vs Revenue")
    assert result["success"] is True
    assert result["chart_type"] == "scatter"


def test_area_chart_success():
    rows = [{"month": "Jan", "revenue": 100}, {"month": "Feb", "revenue": 150}]
    result = create_chart(rows, "area", "month", "revenue", "Area Chart")
    assert result["success"] is True


def test_histogram_success():
    rows = [{"revenue": r} for r in [100, 200, 150, 300, 250, 100, 200]]
    result = create_chart(rows, "histogram", "revenue", "revenue", "Histogram")
    assert result["success"] is True


# ── fig_json is valid JSON ────────────────────────────────────────────────────

def test_fig_json_is_valid_json():
    result = create_chart(SAMPLE_ROWS, "bar", "category", "total_revenue", "Test")
    fig = json.loads(result["fig_json"])
    assert "data" in fig


def test_fig_json_contains_expected_data():
    result = create_chart(SAMPLE_ROWS, "bar", "category", "total_revenue", "Test")
    fig = json.loads(result["fig_json"])
    assert len(fig["data"]) >= 1


# ── HTML file written ─────────────────────────────────────────────────────────

def test_html_file_created():
    result = create_chart(SAMPLE_ROWS, "bar", "category", "total_revenue", "Test", filename="pytest_test_chart")
    assert os.path.exists(result["path"])
    assert result["path"].endswith(".html")


# ── Color grouping ────────────────────────────────────────────────────────────

def test_bar_chart_with_color_col():
    rows = [
        {"category": "Electronics", "month": "Jan", "revenue": 100},
        {"category": "Food",        "month": "Jan", "revenue": 50},
        {"category": "Electronics", "month": "Feb", "revenue": 120},
    ]
    result = create_chart(rows, "bar", "month", "revenue", "Grouped Bar", color_col="category")
    assert result["success"] is True


# ── Error paths ───────────────────────────────────────────────────────────────

def test_empty_rows_returns_error():
    result = create_chart([], "bar", "category", "total_revenue", "Empty")
    assert result["success"] is False
    assert "No data" in result["error"]


def test_unsupported_chart_type():
    result = create_chart(SAMPLE_ROWS, "treemap", "category", "total_revenue", "Unsupported")
    assert result["success"] is False
    assert "Unsupported chart type" in result["error"] or "treemap" in result["error"].lower()


def test_chart_type_case_insensitive():
    result = create_chart(SAMPLE_ROWS, "BAR", "category", "total_revenue", "Case Test")
    assert result["success"] is True
    assert result["chart_type"] == "bar"


def test_missing_column_returns_error():
    result = create_chart(SAMPLE_ROWS, "bar", "nonexistent_col", "total_revenue", "Bad Col")
    assert result["success"] is False
    assert result["error"] is not None


def test_supported_types_constant():
    assert "bar" in SUPPORTED_TYPES
    assert "line" in SUPPORTED_TYPES
    assert "pie" in SUPPORTED_TYPES
    assert "scatter" in SUPPORTED_TYPES
    assert "area" in SUPPORTED_TYPES
    assert "histogram" in SUPPORTED_TYPES
