"""Tests for the Connector class — dialect detection, quoting, SQL expressions."""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tools.connector import get_connector, _detect_dialect


# ── Dialect detection ─────────────────────────────────────────────────────────

def test_detect_duckdb_file_path():
    assert _detect_dialect("/data/mydb.db") == "duckdb"

def test_detect_postgresql():
    assert _detect_dialect("postgresql://user:pass@host/db") == "postgresql"

def test_detect_postgres_alias():
    assert _detect_dialect("postgres://user:pass@host/db") == "postgresql"

def test_detect_mysql():
    assert _detect_dialect("mysql+pymysql://user:pass@host/db") == "mysql"

def test_detect_snowflake():
    assert _detect_dialect("snowflake://user:pass@acct/db/schema") == "snowflake"

def test_detect_bigquery():
    assert _detect_dialect("bigquery://project/dataset") == "bigquery"


# ── Identifier quoting ────────────────────────────────────────────────────────

def test_quote_duckdb(db_path):
    conn = get_connector(db_path)
    assert conn.q("my col") == '"my col"'
    conn.close()

def test_quote_mysql():
    # Instantiate connector just for quoting (no real DB connection needed)
    conn = get_connector.__wrapped__("mysql+pymysql://u:p@h/d") if hasattr(get_connector, "__wrapped__") else None
    # Check via dialect directly
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "mysql"
    assert c.q("my_col") == "`my_col`"

def test_quote_bigquery():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "bigquery"
    assert c.q("col") == "`col`"

def test_quote_snowflake():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "snowflake"
    assert c.q("col") == '"col"'


# ── SQL expression builders (DuckDB connector) ────────────────────────────────

def test_e_approx_distinct_duckdb(db_path):
    conn = get_connector(db_path)
    expr = conn.e_approx_distinct("status")
    assert "APPROX_COUNT_DISTINCT" in expr
    conn.close()

def test_e_approx_distinct_postgresql():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "postgresql"
    assert "COUNT(DISTINCT" in c.e_approx_distinct("col")

def test_e_percentile_duckdb(db_path):
    conn = get_connector(db_path)
    expr = conn.e_percentile("revenue", 0.25)
    assert "PERCENTILE_CONT(0.25)" in expr
    conn.close()

def test_e_percentile_bigquery():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "bigquery"
    expr = c.e_percentile("revenue", 0.25)
    assert "APPROX_QUANTILES" in expr
    assert "OFFSET(25)" in expr

def test_e_percentile_mysql():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "mysql"
    expr = c.e_percentile("revenue", 0.75)
    assert "PERCENT_RANK" in expr

def test_e_corr_duckdb(db_path):
    conn = get_connector(db_path)
    assert conn.e_corr("revenue", "quantity") == 'CORR("revenue", "quantity")'
    conn.close()

def test_e_corr_mysql():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "mysql"
    expr = c.e_corr("a", "b")
    assert "SUM" in expr and "SQRT" in expr

def test_e_median_duckdb(db_path):
    conn = get_connector(db_path)
    assert "MEDIAN" in conn.e_median("revenue")
    conn.close()

def test_e_median_bigquery():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "bigquery"
    assert "APPROX_QUANTILES" in c.e_median("col")

def test_e_sample_duckdb(db_path):
    conn = get_connector(db_path)
    assert "USING SAMPLE" in conn.e_sample(1000, 42)
    conn.close()

def test_e_sample_snowflake():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "snowflake"
    assert "SAMPLE" in c.e_sample(1000, 42)

def test_e_sample_bigquery():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "bigquery"
    assert "RAND()" in c.e_sample(1000)

def test_e_try_cast_duckdb(db_path):
    conn = get_connector(db_path)
    assert "TRY_CAST" in conn.e_try_cast_double("col")
    conn.close()

def test_e_try_cast_bigquery():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "bigquery"
    assert "SAFE_CAST" in c.e_try_cast_double("col")


# ── Live DuckDB queries ───────────────────────────────────────────────────────

def test_list_tables(db_path):
    conn = get_connector(db_path)
    tables = conn.list_tables()
    conn.close()
    assert "orders" in tables
    assert "tiny" in tables

def test_describe_table(db_path):
    conn = get_connector(db_path)
    schema = conn.describe_table("orders")
    conn.close()
    col_names = [r[0] for r in schema]
    assert "order_id" in col_names
    assert "revenue" in col_names

def test_count_rows(db_path):
    conn = get_connector(db_path)
    assert conn.count_rows("tiny") == 3
    conn.close()

def test_execute_returns_tuples(db_path):
    conn = get_connector(db_path)
    rows = conn.execute('SELECT COUNT(*) FROM "orders"')
    conn.close()
    assert isinstance(rows, list)
    assert rows[0][0] == 14

def test_fetchone(db_path):
    conn = get_connector(db_path)
    row = conn.fetchone('SELECT COUNT(*) FROM "tiny"')
    conn.close()
    assert row[0] == 3

def test_fetchdf(db_path):
    conn = get_connector(db_path)
    df = conn.fetchdf('SELECT * FROM "tiny"')
    conn.close()
    assert len(df) == 3
    assert list(df.columns) == ["id", "value", "label"]

def test_create_or_replace_duckdb(db_path):
    stmts = get_connector(db_path).create_or_replace("t", "SELECT 1 AS x")
    assert len(stmts) == 1
    assert "CREATE OR REPLACE" in stmts[0]

def test_create_or_replace_postgresql():
    from tools.connector import Connector
    c = object.__new__(Connector)
    c.dialect = "postgresql"
    stmts = c.create_or_replace("t", "SELECT 1")
    assert len(stmts) == 2
    assert "DROP TABLE" in stmts[0]
