"""
connector.py — Unified database connector.
Supports: DuckDB · PostgreSQL · MySQL · Snowflake · BigQuery

Usage:
    conn = get_connector(uri)
    conn.execute(sql)       → list of tuples
    conn.fetchone(sql)      → single tuple
    conn.fetchdf(sql)       → pd.DataFrame
    conn.write(sql)         → DDL / DML (no return)
    conn.write_many(sqls)   → list of DDL / DML
    conn.close()

SQL expression helpers (return dialect-correct strings):
    conn.q(name)                 quoted identifier
    conn.e_approx_distinct(col)  approx distinct count
    conn.e_percentile(col, p)    p-th percentile  (0.0–1.0)
    conn.e_corr(c1, c2)         Pearson correlation
    conn.e_median(col)           median
    conn.e_skew_kurt(tbl, col)   → (skew, kurt) Python floats
    conn.e_sample(n, seed)       FROM-clause row-sampling modifier
    conn.e_try_cast_double(col)  safe cast to float

Schema helpers:
    conn.list_tables()           → list[str]
    conn.describe_table(table)   → list[(col, type)]
    conn.count_rows(table)       → int
    conn.create_or_replace(tbl, select_sql) → list[str]
"""

import duckdb
import pandas as pd


# ── Dialect detection ─────────────────────────────────────────────────────────

def _detect_dialect(uri: str) -> str:
    u = uri.lower()
    if u.startswith("postgresql://") or u.startswith("postgres://"):
        return "postgresql"
    if u.startswith("mysql"):
        return "mysql"
    if u.startswith("snowflake://"):
        return "snowflake"
    if u.startswith("bigquery://"):
        return "bigquery"
    return "duckdb"


# ── Connector ─────────────────────────────────────────────────────────────────

class Connector:
    def __init__(self, uri: str):
        self.uri = uri
        self.dialect = _detect_dialect(uri)
        self._duck = None
        self._engine = None
        # BigQuery dataset extracted for INFORMATION_SCHEMA queries
        self._bq_dataset = ""
        self._connect()

    # ── Connection management ─────────────────────────────────────────────────

    def _connect(self):
        if self.dialect == "duckdb":
            self._duck = duckdb.connect(self.uri)
        else:
            from sqlalchemy import create_engine
            kwargs = {}
            if self.dialect == "snowflake":
                # Snowflake needs connect_args for some environments
                kwargs["connect_args"] = {"client_session_keep_alive": True}
            elif self.dialect == "bigquery":
                # Extract dataset for INFORMATION_SCHEMA
                stripped = self.uri.replace("bigquery://", "").split("?")[0]
                parts = stripped.split("/")
                self._bq_dataset = parts[1] if len(parts) > 1 else ""
            self._engine = create_engine(self.uri, **kwargs)

    def close(self):
        if self._duck:
            try:
                self._duck.close()
            except Exception:
                pass
        if self._engine:
            self._engine.dispose()

    # ── Query execution ───────────────────────────────────────────────────────

    def execute(self, sql: str) -> list:
        if self.dialect == "duckdb":
            return self._duck.execute(sql).fetchall()
        from sqlalchemy import text
        with self._engine.connect() as c:
            return list(c.execute(text(sql)).fetchall())

    def fetchone(self, sql: str):
        rows = self.execute(sql)
        return rows[0] if rows else None

    def fetchdf(self, sql: str) -> pd.DataFrame:
        if self.dialect == "duckdb":
            return self._duck.execute(sql).fetchdf()
        return pd.read_sql(sql, self._engine)

    def write(self, sql: str):
        if self.dialect == "duckdb":
            self._duck.execute(sql)
        else:
            from sqlalchemy import text
            with self._engine.connect() as c:
                c.execute(text(sql))
                c.commit()

    def write_many(self, sqls: list):
        for sql in sqls:
            self.write(sql)

    # ── Identifier quoting ────────────────────────────────────────────────────

    def q(self, name: str) -> str:
        """Quote an identifier for this dialect."""
        if self.dialect == "mysql":
            return f"`{name}`"
        if self.dialect == "bigquery":
            return f"`{name}`"
        # DuckDB, PostgreSQL, Snowflake — double quotes
        return f'"{name}"'

    # ── SQL expression builders ───────────────────────────────────────────────

    def e_approx_distinct(self, col: str) -> str:
        if self.dialect in ("duckdb", "snowflake", "bigquery"):
            return f"APPROX_COUNT_DISTINCT({self.q(col)})"
        # PostgreSQL, MySQL
        return f"COUNT(DISTINCT {self.q(col)})"

    def e_percentile(self, col: str, p: float) -> str:
        qc = self.q(col)
        if self.dialect == "bigquery":
            # APPROX_QUANTILES returns an array; index = int(p * 100)
            offset = int(p * 100)
            return f"APPROX_QUANTILES({qc}, 100)[OFFSET({offset})]"
        if self.dialect == "mysql":
            # MySQL 8+: window-function approach
            return (
                f"(SELECT MAX(CASE WHEN prank <= {p} THEN {qc} END) "
                f"FROM (SELECT {qc}, "
                f"PERCENT_RANK() OVER (ORDER BY {qc}) AS prank "
                f"FROM __TBL__ WHERE {qc} IS NOT NULL) _pct)"
            )
        # DuckDB, PostgreSQL, Snowflake
        return f"PERCENTILE_CONT({p}) WITHIN GROUP (ORDER BY {qc})"

    def e_corr(self, col1: str, col2: str) -> str:
        q1, q2 = self.q(col1), self.q(col2)
        if self.dialect == "mysql":
            return (
                f"((COUNT(*) * SUM({q1} * {q2}) - SUM({q1}) * SUM({q2})) / "
                f"NULLIF(SQRT("
                f"(COUNT(*) * SUM({q1} * {q1}) - SUM({q1}) * SUM({q1})) * "
                f"(COUNT(*) * SUM({q2} * {q2}) - SUM({q2}) * SUM({q2}))"
                f"), 0))"
            )
        # DuckDB, PostgreSQL, Snowflake, BigQuery all support CORR()
        return f"CORR({q1}, {q2})"

    def e_median(self, col: str) -> str:
        qc = self.q(col)
        if self.dialect == "duckdb":
            return f"MEDIAN({qc})"
        if self.dialect == "bigquery":
            return f"APPROX_QUANTILES({qc}, 2)[OFFSET(1)]"
        if self.dialect == "snowflake":
            return f"MEDIAN({qc})"
        # PostgreSQL, MySQL
        return f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {qc})"

    def e_sample(self, n: int, seed: int = 42) -> str:
        """Returns a FROM-clause modifier for row sampling."""
        if self.dialect == "duckdb":
            return f"USING SAMPLE {n} ROWS REPEATABLE ({seed})"
        if self.dialect == "snowflake":
            return f"SAMPLE ({n} ROWS) SEED ({seed})"
        if self.dialect == "bigquery":
            return f"ORDER BY RAND() LIMIT {n}"
        # PostgreSQL, MySQL
        rand = "RAND()" if self.dialect == "mysql" else "RANDOM()"
        return f"ORDER BY {rand} LIMIT {n}"

    def e_skew_kurt(self, table: str, col: str):
        """
        Returns (skewness, excess_kurtosis) as Python floats.
        DuckDB: native SKEWNESS / KURTOSIS.
        All others: raw power-moments → Python computation.
        """
        qt, qc = self.q(table), self.q(col)
        if self.dialect == "duckdb":
            row = self.fetchone(f"SELECT SKEWNESS({qc}), KURTOSIS({qc}) FROM {qt}")
            sk = round(float(row[0]), 4) if row and row[0] is not None else None
            ku = round(float(row[1]), 4) if row and row[1] is not None else None
            return sk, ku
        # Raw moments — single scan (works on all dialects)
        try:
            row = self.fetchone(f"""
                SELECT COUNT({qc}), SUM({qc}),
                       SUM({qc}*{qc}),
                       SUM({qc}*{qc}*{qc}),
                       SUM({qc}*{qc}*{qc}*{qc})
                FROM {qt} WHERE {qc} IS NOT NULL
            """)
            if not row or row[0] is None or row[0] < 3:
                return None, None
            n, s1, s2, s3, s4 = (float(x) for x in row)
            mean = s1 / n
            m2 = s2 / n - mean ** 2
            if m2 <= 0:
                return None, None
            m3 = s3 / n - 3 * mean * s2 / n + 2 * mean ** 3
            m4 = s4 / n - 4 * mean * s3 / n + 6 * mean ** 2 * s2 / n - 3 * mean ** 4
            return round(m3 / m2 ** 1.5, 4), round(m4 / m2 ** 2 - 3, 4)
        except Exception:
            return None, None

    def e_try_cast_double(self, col: str) -> str:
        qc = self.q(col)
        if self.dialect in ("duckdb", "snowflake"):
            return f"TRY_CAST({qc} AS DOUBLE)"
        if self.dialect == "bigquery":
            return f"SAFE_CAST({qc} AS FLOAT64)"
        if self.dialect == "postgresql":
            return (
                f"CASE WHEN {qc} ~ '^-?[0-9]+(\\.[0-9]+)?$' "
                f"THEN {qc}::DOUBLE PRECISION ELSE NULL END"
            )
        # MySQL
        return (
            f"CASE WHEN {qc} REGEXP '^-?[0-9]+(\\.[0-9]+)?$' "
            f"THEN CAST({qc} AS DOUBLE) ELSE NULL END"
        )

    # ── Schema introspection ──────────────────────────────────────────────────

    def list_tables(self) -> list:
        if self.dialect == "duckdb":
            return [r[0] for r in self.execute("SHOW TABLES")]

        if self.dialect == "postgresql":
            return [r[0] for r in self.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            )]

        if self.dialect == "mysql":
            return [r[0] for r in self.execute("SHOW TABLES")]

        if self.dialect == "snowflake":
            return [r[0] for r in self.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = CURRENT_SCHEMA() AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            )]

        if self.dialect == "bigquery":
            # Use SQLAlchemy inspection — handles project/dataset context
            from sqlalchemy import inspect
            return inspect(self._engine).get_table_names()

        return []

    def describe_table(self, table: str) -> list:
        """Returns list of (col_name, col_type) tuples."""
        if self.dialect == "duckdb":
            return [(r[0], r[1]) for r in self.execute(f'DESCRIBE {self.q(table)}')]

        if self.dialect == "postgresql":
            return [(r[0], r[1]) for r in self.execute(f"""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = '{table}' AND table_schema = 'public'
                ORDER BY ordinal_position
            """)]

        if self.dialect == "mysql":
            return [(r[0], r[1]) for r in self.execute(f"""
                SELECT COLUMN_NAME, COLUMN_TYPE
                FROM information_schema.COLUMNS
                WHERE TABLE_NAME = '{table}' AND TABLE_SCHEMA = DATABASE()
                ORDER BY ORDINAL_POSITION
            """)]

        if self.dialect == "snowflake":
            return [(r[0], r[1]) for r in self.execute(f"""
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = UPPER('{table}')
                  AND table_schema = CURRENT_SCHEMA()
                ORDER BY ordinal_position
            """)]

        if self.dialect == "bigquery":
            from sqlalchemy import inspect
            cols = inspect(self._engine).get_columns(table)
            return [(c["name"], str(c["type"])) for c in cols]

        return []

    def count_rows(self, table: str) -> int:
        row = self.fetchone(f"SELECT COUNT(*) FROM {self.q(table)}")
        return int(row[0]) if row else 0

    def create_or_replace(self, table: str, select_sql: str) -> list:
        """Returns list of SQL strings to create/replace a table."""
        qt = self.q(table)
        # DuckDB, Snowflake, BigQuery support CREATE OR REPLACE TABLE
        if self.dialect in ("duckdb", "snowflake", "bigquery"):
            return [f"CREATE OR REPLACE TABLE {qt} AS {select_sql}"]
        # PostgreSQL, MySQL need DROP + CREATE
        return [
            f"DROP TABLE IF EXISTS {qt}",
            f"CREATE TABLE {qt} AS {select_sql}",
        ]


# ── Factory ───────────────────────────────────────────────────────────────────

def get_connector(uri: str) -> Connector:
    """
    Return a Connector for the given URI.

    DuckDB      file path           /path/to/file.db
    PostgreSQL                      postgresql://user:pass@host:5432/dbname
    MySQL                           mysql+pymysql://user:pass@host:3306/dbname
    Snowflake                       snowflake://user:pass@account/database/schema?warehouse=wh
    BigQuery                        bigquery://project/dataset
    """
    return Connector(uri)
