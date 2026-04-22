"""
detect_outliers — IQR and Z-score outlier detection via SQL push-down.
Works on DuckDB, PostgreSQL, and MySQL. No full table load.
"""

from .connector import get_connector, Connector

_NUMERIC_KEYWORDS = (
    "INT", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC",
    "REAL", "BIGINT", "HUGEINT", "UBIGINT", "UINTEGER",
    "SMALLINT", "TINYINT", "INTEGER", "SERIAL", "BIGSERIAL",
)


def _is_numeric(t: str) -> bool:
    return any(k in t.upper() for k in _NUMERIC_KEYWORDS)


def detect_outliers(
    table: str,
    db_path: str,
    columns: list = None,
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    save_outliers: bool = True,
) -> dict:
    conn = get_connector(db_path)
    try:
        return _detect(conn, table, columns, method,
                       iqr_multiplier, zscore_threshold, save_outliers)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def _detect(conn: Connector, table, columns, method,
            iqr_multiplier, zscore_threshold, save_outliers):
    qt = conn.q(table)
    schema = conn.describe_table(table)
    col_types = {r[0]: r[1] for r in schema}
    numeric_cols = [c for c in col_types if _is_numeric(col_types[c])]

    target_cols = [c for c in (columns or numeric_cols) if c in numeric_cols]
    if not target_cols:
        return {"success": False, "error": "No numeric columns found to analyse."}

    row_count = conn.count_rows(table)

    # ── IQR fences via percentile expressions ─────────────────────────────────
    iqr_fences = {}
    if method in ("iqr", "both"):
        if conn.dialect in ("duckdb", "postgresql"):
            # Batch all percentile pairs in one scan
            parts = []
            for c in target_cols:
                parts += [conn.e_percentile(c, 0.25), conn.e_percentile(c, 0.75)]
            row = conn.fetchone(f"SELECT {', '.join(parts)} FROM {qt}")
            for i, c in enumerate(target_cols):
                q1, q3 = row[i * 2], row[i * 2 + 1]
                if q1 is not None and q3 is not None:
                    iqr = float(q3) - float(q1)
                    iqr_fences[c] = (
                        float(q1) - iqr_multiplier * iqr,
                        float(q3) + iqr_multiplier * iqr,
                    )
        else:
            # MySQL: per-column window-function query
            for c in target_cols:
                qc = conn.q(c)
                row = conn.fetchone(f"""
                    SELECT
                      MAX(CASE WHEN prank <= 0.25 THEN {qc} END),
                      MAX(CASE WHEN prank <= 0.75 THEN {qc} END)
                    FROM (
                      SELECT {qc},
                             PERCENT_RANK() OVER (ORDER BY {qc}) AS prank
                      FROM {qt} WHERE {qc} IS NOT NULL
                    ) _p
                """)
                if row and row[0] is not None and row[1] is not None:
                    q1, q3 = float(row[0]), float(row[1])
                    iqr = q3 - q1
                    iqr_fences[c] = (
                        q1 - iqr_multiplier * iqr,
                        q3 + iqr_multiplier * iqr,
                    )

    # ── Z-score params — single scan ──────────────────────────────────────────
    zscore_params = {}
    if method in ("zscore", "both"):
        z_parts = []
        for c in target_cols:
            qc = conn.q(c)
            z_parts += [f"AVG({qc})", f"STDDEV_SAMP({qc})"]
        z_row = conn.fetchone(f"SELECT {', '.join(z_parts)} FROM {qt}")
        for i, c in enumerate(target_cols):
            mean, std = z_row[i * 2], z_row[i * 2 + 1]
            if mean is not None and std and float(std) > 0:
                zscore_params[c] = (float(mean), float(std))

    # ── Per-column outlier counts via SQL WHERE ───────────────────────────────
    column_results = {}
    combined_wheres = []

    for c in target_cols:
        qc = conn.q(c)
        col_result = {"column": c}
        col_wheres = []

        if c in iqr_fences:
            lo, hi = iqr_fences[c]
            cnt = conn.fetchone(
                f"SELECT COUNT(*) FROM {qt} WHERE {qc} < {lo} OR {qc} > {hi}"
            )[0]
            col_result["iqr"] = {
                "lower_fence": round(lo, 4), "upper_fence": round(hi, 4),
                "outlier_count": cnt,
                "outlier_pct": round(cnt / row_count * 100, 2) if row_count else 0,
            }
            col_wheres.append(f"({qc} < {lo} OR {qc} > {hi})")

        if c in zscore_params:
            mean, std = zscore_params[c]
            cnt = conn.fetchone(
                f"SELECT COUNT(*) FROM {qt} "
                f"WHERE ABS(({qc} - {mean}) / {std}) > {zscore_threshold}"
            )[0]
            col_result["zscore"] = {
                "threshold": zscore_threshold,
                "outlier_count": cnt,
                "outlier_pct": round(cnt / row_count * 100, 2) if row_count else 0,
            }
            col_wheres.append(
                f"(ABS(({qc} - {mean}) / {std}) > {zscore_threshold})"
            )

        if col_wheres:
            combined = " OR ".join(col_wheres)
            col_result["total_outliers"] = conn.fetchone(
                f"SELECT COUNT(*) FROM {qt} WHERE {combined}"
            )[0]
            combined_wheres.append(f"({combined})")
        else:
            col_result["total_outliers"] = 0

        column_results[c] = col_result

    # ── Total outlier rows + optional save ────────────────────────────────────
    total_outlier_rows = 0
    outlier_table = None
    sample_outliers = []

    if combined_wheres:
        full_where = " OR ".join(combined_wheres)
        total_outlier_rows = conn.fetchone(
            f"SELECT COUNT(*) FROM {qt} WHERE {full_where}"
        )[0]

        if save_outliers and total_outlier_rows > 0:
            outlier_table = f"{table}_outliers"
            conn.write_many(
                conn.create_or_replace(
                    outlier_table,
                    f"SELECT * FROM {qt} WHERE {full_where}",
                )
            )

        sample_df = conn.fetchdf(
            f"SELECT * FROM {qt} WHERE {full_where} LIMIT 10"
        )
        sample_outliers = sample_df.to_dict(orient="records")

    return {
        "success": True,
        "table": table,
        "total_rows": row_count,
        "total_outlier_rows": total_outlier_rows,
        "outlier_row_pct": round(total_outlier_rows / row_count * 100, 2) if row_count else 0,
        "method": method,
        "column_results": column_results,
        "sample_outliers": sample_outliers,
        "outliers_saved_to": outlier_table,
    }
