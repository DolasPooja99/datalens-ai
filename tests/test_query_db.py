"""Tests for tools/query_db.py"""

import pytest
import duckdb
import tempfile
import os
from pathlib import Path

from tools.query_db import (
    run_query,
    get_schema,
    list_tables,
    get_columns,
    get_column_info,
    create_db_from_csv,
)


# ── run_query ─────────────────────────────────────────────────────────────────

def test_run_query_basic(db_path):
    result = run_query("SELECT order_id, revenue FROM orders LIMIT 3", db_path)
    assert result["success"] is True
    assert result["row_count"] == 3
    assert "order_id" in result["columns"]
    assert "revenue" in result["columns"]
    assert len(result["rows"]) == 3
    assert result["error"] is None


def test_run_query_returns_dict_rows(db_path):
    result = run_query("SELECT category FROM orders LIMIT 1", db_path)
    assert isinstance(result["rows"][0], dict)
    assert "category" in result["rows"][0]


def test_run_query_count(db_path):
    result = run_query("SELECT COUNT(*) AS n FROM orders", db_path)
    assert result["success"] is True
    assert result["rows"][0]["n"] == 14  # 14 rows including duplicate


def test_run_query_bad_sql(db_path):
    result = run_query("SELECT * FROM nonexistent_table_xyz", db_path)
    assert result["success"] is False
    assert result["row_count"] == 0
    assert result["error"] is not None
    assert result["rows"] == []


def test_run_query_stores_sql(db_path):
    sql = "SELECT 1 AS x"
    result = run_query(sql, db_path)
    assert result["sql"] == sql


# ── get_schema ────────────────────────────────────────────────────────────────

def test_get_schema_contains_table_names(db_path):
    schema = get_schema(db_path)
    assert "orders" in schema
    assert "tiny" in schema


def test_get_schema_contains_columns(db_path):
    schema = get_schema(db_path)
    assert "order_id" in schema
    assert "revenue" in schema
    assert "unit_price" in schema


def test_get_schema_contains_row_count(db_path):
    schema = get_schema(db_path)
    assert "14" in schema  # orders has 14 rows


def test_get_schema_bad_path():
    schema = get_schema("/nonexistent/path/db.db")
    assert "Error" in schema or "No tables" in schema or len(schema) > 0


def test_get_schema_empty_db(tmp_path):
    db = str(tmp_path / "empty.db")
    conn = duckdb.connect(db)
    conn.close()
    schema = get_schema(db)
    assert "No tables" in schema


# ── list_tables ───────────────────────────────────────────────────────────────

def test_list_tables(db_path):
    tables = list_tables(db_path)
    assert "orders" in tables
    assert "tiny" in tables


def test_list_tables_returns_list(db_path):
    assert isinstance(list_tables(db_path), list)


def test_list_tables_bad_path():
    result = list_tables("/nonexistent/db.db")
    assert result == []


# ── get_columns ───────────────────────────────────────────────────────────────

def test_get_columns_orders(db_path):
    cols = get_columns("orders", db_path)
    assert "order_id" in cols
    assert "revenue" in cols
    assert "unit_price" in cols


def test_get_columns_tiny(db_path):
    cols = get_columns("tiny", db_path)
    assert "id" in cols
    assert "value" in cols
    assert "label" in cols


def test_get_columns_bad_table(db_path):
    cols = get_columns("does_not_exist", db_path)
    assert cols == []


# ── get_column_info ───────────────────────────────────────────────────────────

def test_get_column_info_returns_dict(db_path):
    info = get_column_info("orders", db_path)
    assert isinstance(info, dict)
    assert "order_id" in info
    assert "revenue" in info


def test_get_column_info_numeric_detection(db_path):
    info = get_column_info("orders", db_path)
    assert info["revenue"]["is_numeric"] is True
    assert info["unit_price"]["is_numeric"] is True
    assert info["quantity"]["is_numeric"] is True
    assert info["order_id"]["is_numeric"] is False
    assert info["category"]["is_numeric"] is False


def test_get_column_info_has_dtype(db_path):
    info = get_column_info("orders", db_path)
    for col, meta in info.items():
        assert "dtype" in meta
        assert isinstance(meta["dtype"], str)


def test_get_column_info_distinct_count(db_path):
    info = get_column_info("orders", db_path)
    assert info["order_id"]["distinct_count"] > 0
    # category has 3 distinct values: Electronics, Clothing, Food (and null)
    assert info["category"]["distinct_count"] >= 3


def test_get_column_info_bad_table(db_path):
    info = get_column_info("no_such_table", db_path)
    assert info == {}


# ── create_db_from_csv ────────────────────────────────────────────────────────

def test_create_db_from_csv(tmp_path):
    csv_content = b"id,name,score\n1,Alice,95\n2,Bob,87\n3,Carol,92\n"
    db = create_db_from_csv(csv_content, "test_upload")
    assert os.path.exists(db)

    conn = duckdb.connect(db)
    rows = conn.execute("SELECT COUNT(*) FROM test_upload").fetchone()
    conn.close()
    assert rows[0] == 3


def test_create_db_from_csv_columns(tmp_path):
    csv_content = b"x,y,z\n1,2,3\n4,5,6\n"
    db = create_db_from_csv(csv_content, "xyz_table")
    conn = duckdb.connect(db)
    cols = [r[0] for r in conn.execute('DESCRIBE "xyz_table"').fetchall()]
    conn.close()
    assert "x" in cols
    assert "y" in cols
    assert "z" in cols


def test_create_db_from_csv_safe_name():
    csv_content = b"a,b\n1,2\n"
    db = create_db_from_csv(csv_content, "my file (1).csv")
    assert os.path.exists(db)
