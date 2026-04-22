"""
clean_data — SQL push-down data cleaning via the unified Connector.
Works on DuckDB, PostgreSQL, and MySQL.
Computes fill values via SQL aggregates, writes cleaned table with one CTAS.
"""

from .connector import get_connector, Connector

_NUMERIC_KEYWORDS = (
    "INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC",
    "REAL", "BIGINT", "HUGEINT", "UBIGINT", "UINTEGER",
    "SMALLINT", "TINYINT", "INTEGER", "SERIAL", "BIGSERIAL",
)
_DATETIME_KEYWORDS = ("DATE", "TIME", "TIMESTAMP", "INTERVAL")


def _is_numeric(t: str) -> bool:
    return any(k in t.upper() for k in _NUMERIC_KEYWORDS)


def _is_datetime(t: str) -> bool:
    return any(k in t.upper() for k in _DATETIME_KEYWORDS)


def _lit(val) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, str):
        return "'" + val.replace("'", "''") + "'"
    return str(val)


def clean_table(
    table: str,
    db_path: str,
    fill_numeric: str = "mean",
    fill_categorical: str = "mode",
    drop_duplicates: bool = True,
    output_table: str = None,
) -> dict:
    conn = get_connector(db_path)
    try:
        return _clean(conn, table, fill_numeric, fill_categorical,
                      drop_duplicates, output_table)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def _clean(conn: Connector, table, fill_numeric, fill_categorical,
           drop_duplicates, output_table):
    qt = conn.q(table)
    schema = conn.describe_table(table)
    col_names = [r[0] for r in schema]
    col_types = {r[0]: r[1] for r in schema}

    numeric_cols = [c for c in col_names if _is_numeric(col_types[c])]
    cat_cols = [c for c in col_names
                if not _is_numeric(col_types[c]) and not _is_datetime(col_types[c])]

    # ── Before stats ──────────────────────────────────────────────────────────
    row_count = conn.count_rows(table)
    null_exprs = [f"COUNT(*) - COUNT({conn.q(c)})" for c in col_names]
    null_row = conn.fetchone(f"SELECT {', '.join(null_exprs)} FROM {qt}")
    null_before = {col_names[i]: (null_row[i] or 0) for i in range(len(col_names))}
    total_null_before = sum(null_before.values())

    # ── Detect coercible string columns (≥80% parse as numeric) ──────────────
    coerce_cols = []
    for c in cat_cols:
        qc = conn.q(c)
        row = conn.fetchone(f"""
            SELECT COUNT(*), COUNT({conn.e_try_cast_double(c)})
            FROM {qt} WHERE {qc} IS NOT NULL
        """)
        if row and row[0] and row[1] and row[1] / row[0] >= 0.8:
            coerce_cols.append(c)

    # ── Compute fill values via SQL ───────────────────────────────────────────
    fill_values = {}

    if numeric_cols and fill_numeric in ("mean", "median", "zero"):
        if fill_numeric == "zero":
            for c in numeric_cols:
                fill_values[c] = 0
        else:
            if fill_numeric == "mean":
                agg = [f"AVG({conn.q(c)})" for c in numeric_cols]
            else:
                agg = [conn.e_median(c) for c in numeric_cols]
            row = conn.fetchone(f"SELECT {', '.join(agg)} FROM {qt}")
            for i, c in enumerate(numeric_cols):
                fill_values[c] = row[i]

    for c in cat_cols:
        if c in coerce_cols or fill_categorical != "mode":
            continue
        top = conn.fetchone(f"""
            SELECT {conn.q(c)} FROM {qt}
            WHERE {conn.q(c)} IS NOT NULL
            GROUP BY {conn.q(c)}
            ORDER BY COUNT(*) DESC
            LIMIT 1
        """)
        fill_values[c] = top[0] if top else "Unknown"

    # ── Build SELECT expressions for CTAS ─────────────────────────────────────
    select_parts = []
    where_clauses = []
    changes = []

    for c in col_names:
        qc = conn.q(c)
        null_count = null_before.get(c, 0)

        if c in coerce_cols:
            select_parts.append(f"{conn.e_try_cast_double(c)} AS {qc}")
            changes.append(f"Coerced '{c}' to numeric")
            continue

        if c in numeric_cols and null_count > 0:
            if fill_numeric == "drop":
                where_clauses.append(f"{qc} IS NOT NULL")
                changes.append(f"Will drop rows where '{c}' is null ({null_count} nulls)")
                select_parts.append(qc)
            else:
                fv = _lit(fill_values.get(c))
                select_parts.append(f"COALESCE({qc}, {fv}) AS {qc}")
                changes.append(f"Filled {null_count} nulls in '{c}' with {fill_numeric} ({fv})")
            continue

        if c in cat_cols and null_count > 0:
            if fill_categorical == "drop":
                where_clauses.append(f"{qc} IS NOT NULL")
                changes.append(f"Will drop rows where '{c}' is null ({null_count} nulls)")
                select_parts.append(qc)
            elif fill_categorical == "unknown":
                select_parts.append(f"COALESCE({qc}, 'Unknown') AS {qc}")
                changes.append(f"Filled {null_count} nulls in '{c}' with 'Unknown'")
            else:
                fv = _lit(fill_values.get(c, "Unknown"))
                select_parts.append(f"COALESCE({qc}, {fv}) AS {qc}")
                changes.append(f"Filled {null_count} nulls in '{c}' with mode ({fv})")
            continue

        select_parts.append(qc)

    # ── Execute CTAS ──────────────────────────────────────────────────────────
    out = output_table or f"{table}_cleaned"
    where_clause = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    distinct_kw = "DISTINCT" if drop_duplicates else ""
    select_sql = (
        f"SELECT {distinct_kw} {', '.join(select_parts)} FROM {qt} {where_clause}"
    )
    conn.write_many(conn.create_or_replace(out, select_sql))

    # ── After stats ───────────────────────────────────────────────────────────
    cleaned_rows = conn.count_rows(out)
    out_null_row = conn.fetchone(
        f"SELECT {', '.join([f'COUNT(*) - COUNT({conn.q(c)})' for c in col_names])} "
        f"FROM {conn.q(out)}"
    )
    total_null_after = sum(v or 0 for v in out_null_row)

    rows_removed = row_count - cleaned_rows
    if drop_duplicates and rows_removed > 0:
        changes.insert(0, f"Removed {rows_removed} duplicate rows")
    elif drop_duplicates:
        changes.insert(0, "No duplicate rows found")

    if not changes:
        changes = ["No changes needed — data was already clean"]

    return {
        "success": True,
        "original_rows": row_count,
        "cleaned_rows": cleaned_rows,
        "rows_removed": rows_removed,
        "original_null_cells": total_null_before,
        "remaining_null_cells": total_null_after,
        "output_table": out,
        "changes": changes,
    }
