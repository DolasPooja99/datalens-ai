"""
profile_data — SQL push-down profiling via the unified Connector.
Works on DuckDB, PostgreSQL, and MySQL. Never loads the full table.
"""

from .connector import get_connector, Connector


_NUMERIC_KEYWORDS = (
    "INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC",
    "REAL", "BIGINT", "HUGEINT", "UBIGINT", "UINTEGER",
    "SMALLINT", "TINYINT", "USMALLINT", "UTINYINT",
    "INTEGER", "SERIAL", "BIGSERIAL",
)
_DATETIME_KEYWORDS = ("DATE", "TIME", "TIMESTAMP", "INTERVAL")


def _is_numeric(t: str) -> bool:
    t = t.upper()
    return any(k in t for k in _NUMERIC_KEYWORDS)


def _is_datetime(t: str) -> bool:
    return any(k in t.upper() for k in _DATETIME_KEYWORDS)


def _f(v, digits=4):
    return round(float(v), digits) if v is not None else None


def profile_table(table: str, db_path: str) -> dict:
    conn = get_connector(db_path)
    try:
        return _profile(conn, table)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def _profile(conn: Connector, table: str) -> dict:
    qt = conn.q(table)
    schema = conn.describe_table(table)
    if not schema:
        return {"success": False, "error": f"Table '{table}' not found."}

    col_names = [r[0] for r in schema]
    col_types = {r[0]: r[1] for r in schema}
    numeric_cols  = [c for c in col_names if _is_numeric(col_types[c])]
    datetime_cols = [c for c in col_names if _is_datetime(col_types[c])]
    cat_cols      = [c for c in col_names if c not in numeric_cols and c not in datetime_cols]

    # ── Row / duplicate count ─────────────────────────────────────────────────
    row_count = conn.count_rows(table)
    distinct_count = conn.fetchone(
        f"SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {qt}) _d"
    )[0]

    # ── Null counts — single scan ─────────────────────────────────────────────
    null_exprs = [f"COUNT(*) - COUNT({conn.q(c)})" for c in col_names]
    null_row = conn.fetchone(f"SELECT {', '.join(null_exprs)} FROM {qt}")
    null_counts = {col_names[i]: (null_row[i] or 0) for i in range(len(col_names))}

    # ── Distinct counts — single scan ─────────────────────────────────────────
    dist_exprs = [conn.e_approx_distinct(c) for c in col_names]
    dist_row = conn.fetchone(f"SELECT {', '.join(dist_exprs)} FROM {qt}")
    distinct_counts = {col_names[i]: (dist_row[i] or 0) for i in range(len(col_names))}

    # ── Numeric stats ─────────────────────────────────────────────────────────
    numeric_stats = {}
    if numeric_cols:
        if conn.dialect in ("duckdb", "postgresql"):
            # Single-scan batch for DuckDB / PostgreSQL
            parts = []
            for c in numeric_cols:
                qc = conn.q(c)
                parts += [
                    f"MIN({qc})", f"MAX({qc})", f"AVG({qc})",
                    conn.e_median(c),
                    f"STDDEV_SAMP({qc})",
                    conn.e_percentile(c, 0.25),
                    conn.e_percentile(c, 0.75),
                ]
            row = conn.fetchone(f"SELECT {', '.join(parts)} FROM {qt}")
            for i, c in enumerate(numeric_cols):
                off = i * 7
                r = row[off: off + 7]
                skew, kurt = conn.e_skew_kurt(table, c)
                numeric_stats[c] = {
                    "min": _f(r[0]), "max": _f(r[1]), "mean": _f(r[2]),
                    "median": _f(r[3]), "std": _f(r[4]),
                    "q25": _f(r[5]), "q75": _f(r[6]),
                    "skew": skew, "kurtosis": kurt,
                }
        else:
            # MySQL: per-column queries
            for c in numeric_cols:
                qc = conn.q(c)
                row = conn.fetchone(f"""
                    SELECT MIN({qc}), MAX({qc}), AVG({qc}), STDDEV_SAMP({qc})
                    FROM {qt}
                """)
                # Percentiles via window function
                pct_row = conn.fetchone(f"""
                    SELECT
                      MAX(CASE WHEN prank <= 0.25 THEN {qc} END),
                      MAX(CASE WHEN prank <= 0.50 THEN {qc} END),
                      MAX(CASE WHEN prank <= 0.75 THEN {qc} END)
                    FROM (
                      SELECT {qc},
                             PERCENT_RANK() OVER (ORDER BY {qc}) AS prank
                      FROM {qt} WHERE {qc} IS NOT NULL
                    ) _p
                """)
                skew, kurt = conn.e_skew_kurt(table, c)
                numeric_stats[c] = {
                    "min": _f(row[0]), "max": _f(row[1]),
                    "mean": _f(row[2]), "std": _f(row[3]),
                    "q25": _f(pct_row[0]), "median": _f(pct_row[1]),
                    "q75": _f(pct_row[2]),
                    "skew": skew, "kurtosis": kurt,
                }

    # ── Top values for categorical cols ───────────────────────────────────────
    top_values = {}
    for c in cat_cols[:20]:
        rows = conn.execute(f"""
            SELECT {conn.q(c)}, COUNT(*) AS cnt
            FROM {qt}
            WHERE {conn.q(c)} IS NOT NULL
            GROUP BY {conn.q(c)}
            ORDER BY cnt DESC
            LIMIT 5
        """)
        top_values[c] = {str(r[0]): r[1] for r in rows}

    # ── Pearson correlations ──────────────────────────────────────────────────
    correlations = {}
    if len(numeric_cols) >= 2:
        pairs = [
            (c1, c2)
            for i, c1 in enumerate(numeric_cols)
            for c2 in numeric_cols[i + 1:]
        ]
        corr_exprs = [conn.e_corr(c1, c2) for c1, c2 in pairs]
        corr_row = conn.fetchone(f"SELECT {', '.join(corr_exprs)} FROM {qt}")
        for c in numeric_cols:
            correlations[c] = {cc: (1.0 if cc == c else 0.0) for cc in numeric_cols}
        for i, (c1, c2) in enumerate(pairs):
            val = _f(corr_row[i], 3) or 0.0
            correlations[c1][c2] = val
            correlations[c2][c1] = val

    # ── Assemble result ───────────────────────────────────────────────────────
    columns = {}
    for c in col_names:
        stat = {
            "dtype": col_types[c],
            "null_count": null_counts[c],
            "null_pct": round(null_counts[c] / row_count * 100, 2) if row_count else 0,
            "distinct_count": distinct_counts[c],
        }
        if c in numeric_stats:
            stat.update(numeric_stats[c])
        elif c in top_values:
            stat["top_values"] = top_values[c]
        columns[c] = stat

    return {
        "success": True,
        "table": table,
        "row_count": row_count,
        "column_count": len(col_names),
        "duplicate_rows": row_count - distinct_count,
        "total_null_cells": sum(null_counts.values()),
        "columns": columns,
        "correlations": correlations,
    }
