"""
query_db — Text-to-SQL tool using DuckDB.
Supports any DuckDB database or CSV uploaded by the user.
"""

import duckdb
import pandas as pd
from pathlib import Path
from tools.connector import get_connector

UPLOADS_DIR = Path(__file__).parent.parent.parent / "data" / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

DEMO_DB_PATH = str(Path(__file__).parent.parent.parent / "data" / "ecommerce.db")


def get_schema(db_path: str) -> str:
    """Introspect all tables and return a human-readable schema string."""
    try:
        conn = duckdb.connect(db_path)
        tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        if not tables:
            conn.close()
            return "No tables found in database."

        lines = []
        for table in tables:
            cols = conn.execute(f'DESCRIBE "{table}"').fetchall()
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            lines.append(f"Table: {table}  ({row_count:,} rows)")
            lines.append("Columns:")
            for col in cols:
                lines.append(f"  {col[0]:<25} {col[1]}")
            lines.append("")

        conn.close()
        return "\n".join(lines)
    except Exception as e:
        return f"Error reading schema: {e}"


def run_query(sql: str, db_path: str) -> dict:
    """Execute a SQL query and return results as a list of dicts."""
    try:
        conn = duckdb.connect(db_path)
        result = conn.execute(sql).fetchdf()
        conn.close()
        return {
            "success": True,
            "columns": list(result.columns),
            "rows": result.to_dict(orient="records"),
            "row_count": len(result),
            "sql": sql,
            "error": None,
        }
    except Exception as e:
        return {
            "success": False,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "sql": sql,
            "error": str(e),
        }


def create_db_from_csv(csv_bytes: bytes, name: str) -> str:
    """Load a CSV into a new DuckDB database and return its path."""
    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
    csv_path = UPLOADS_DIR / f"{safe_name}.csv"
    db_path = UPLOADS_DIR / f"{safe_name}.db"

    csv_path.write_bytes(csv_bytes)

    conn = duckdb.connect(str(db_path))
    conn.execute(f'DROP TABLE IF EXISTS "{safe_name}"')
    conn.execute(f"""
        CREATE TABLE "{safe_name}" AS
        SELECT * FROM read_csv_auto('{csv_path}', header=True)
    """)
    conn.close()

    return str(db_path)


def save_uploaded_db(db_bytes: bytes, name: str) -> str:
    """Save an uploaded DuckDB file and return its path."""
    safe_name = "".join(c if c.isalnum() or c in "_-." else "_" for c in name)
    db_path = UPLOADS_DIR / safe_name
    db_path.write_bytes(db_bytes)
    return str(db_path)


def list_tables(db_path: str) -> list[str]:
    """Return all table names in the database."""
    try:
        conn = get_connector(db_path)
        tables = conn.list_tables()
        conn.close()
        return tables
    except Exception:
        return []


def get_columns(table: str, db_path: str) -> list[str]:
    """Return column names for a given table."""
    try:
        conn = get_connector(db_path)
        cols = [r[0] for r in conn.describe_table(table)]
        conn.close()
        return cols
    except Exception:
        return []


_NUMERIC_KEYWORDS = (
    "INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC",
    "REAL", "BIGINT", "HUGEINT", "UBIGINT", "UINTEGER",
    "SMALLINT", "TINYINT", "USMALLINT", "UTINYINT",
    "INTEGER", "SERIAL", "BIGSERIAL",
)


def get_column_info(table: str, db_path: str) -> dict:
    """
    Return per-column metadata for a table — no full data load.
    {col: {dtype, is_numeric, distinct_count}}
    """
    try:
        conn = get_connector(db_path)
        schema = conn.describe_table(table)
        col_names = [r[0] for r in schema]
        col_types = {r[0]: r[1] for r in schema}

        dist_exprs = [conn.e_approx_distinct(c) for c in col_names]
        qt = conn.q(table)
        dist_row = conn.fetchone(f'SELECT {", ".join(dist_exprs)} FROM {qt}')
        conn.close()

        result = {}
        for i, c in enumerate(col_names):
            t = col_types[c].upper()
            result[c] = {
                "dtype": col_types[c],
                "is_numeric": any(k in t for k in _NUMERIC_KEYWORDS),
                "distinct_count": dist_row[i] or 0,
            }
        return result
    except Exception:
        return {}
