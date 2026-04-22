"""
feature_select — Feature ranking via the unified Connector.
Pearson correlations pushed to SQL via CORR(). MI uses a capped sample.
Works on DuckDB, PostgreSQL, and MySQL.
"""

import numpy as np
from scipy import stats as scipy_stats
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif

from .connector import get_connector, Connector

_MI_SAMPLE = 50_000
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


def select_features(table: str, target_col: str, db_path: str, top_n: int = 10) -> dict:
    conn = get_connector(db_path)
    try:
        return _select(conn, table, target_col, top_n)
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


def _select(conn: Connector, table, target_col, top_n):
    qt = conn.q(table)
    schema = conn.describe_table(table)
    col_names = [r[0] for r in schema]
    col_types = {r[0]: r[1] for r in schema}

    if target_col not in col_names:
        return {"success": False, "error": f"Target column '{target_col}' not found."}

    feature_cols_all = [c for c in col_names if c != target_col]
    row_count = conn.count_rows(table)

    # ── Skip high-cardinality ID-like columns ─────────────────────────────────
    card_exprs = [conn.e_approx_distinct(c) for c in feature_cols_all]
    card_row = conn.fetchone(f"SELECT {', '.join(card_exprs)} FROM {qt}")
    cardinality = {feature_cols_all[i]: (card_row[i] or 0)
                   for i in range(len(feature_cols_all))}

    feature_cols = [
        c for c in feature_cols_all
        if cardinality.get(c, 0) <= row_count * 0.5
        or _is_numeric(col_types[c])
    ]

    target_is_numeric = _is_numeric(col_types[target_col])

    # ── SQL Pearson correlations for numeric features → numeric target ─────────
    pearson, p_values = {}, {}
    if target_is_numeric:
        num_features = [c for c in feature_cols if _is_numeric(col_types[c])]
        if num_features:
            corr_exprs = [conn.e_corr(c, target_col) for c in num_features]
            corr_row = conn.fetchone(f"SELECT {', '.join(corr_exprs)} FROM {qt}")
            for i, c in enumerate(num_features):
                r = corr_row[i]
                if r is not None:
                    r_val = float(r)
                    pearson[c] = round(r_val, 4)
                    if abs(r_val) < 1.0 and row_count > 2:
                        t_stat = r_val * ((row_count - 2) ** 0.5) / (
                            (1 - r_val ** 2) ** 0.5
                        )
                        p_values[c] = round(
                            float(2 * scipy_stats.t.sf(abs(t_stat), df=row_count - 2)),
                            6,
                        )

    # ── Sample for mutual information ─────────────────────────────────────────
    cols_to_load = list({target_col} | set(feature_cols))
    quoted = ", ".join(conn.q(c) for c in cols_to_load)
    sample_mod = conn.e_sample(_MI_SAMPLE, seed=42) if row_count > _MI_SAMPLE else ""

    if conn.dialect == "duckdb":
        df = conn.fetchdf(f"SELECT {quoted} FROM {qt} {sample_mod}")
    else:
        # For PG/MySQL the sample modifier is ORDER BY RANDOM() LIMIT n
        # which must come after WHERE — place it at end
        df = conn.fetchdf(f"SELECT {quoted} FROM {qt} {sample_mod}")

    df = df.dropna(subset=[target_col])
    n_sample = len(df)

    # ── Encode target ─────────────────────────────────────────────────────────
    if target_is_numeric:
        y = df[target_col].values
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[target_col].astype(str))

    # ── Build feature matrix ──────────────────────────────────────────────────
    import pandas as pd
    X_parts, col_names_used, discrete_mask = [], [], []

    for c in feature_cols:
        if c not in df.columns:
            continue
        s = df[c].copy()
        if _is_datetime(col_types.get(c, "")):
            s_enc = s.map(lambda x: x.toordinal() if pd.notna(x) else np.nan)
            s_enc = s_enc.fillna(s_enc.mean() if s_enc.notna().any() else 0)
            X_parts.append(s_enc.values.reshape(-1, 1))
            discrete_mask.append(False)
        elif _is_numeric(col_types.get(c, "")):
            s_enc = s.fillna(s.mean() if s.notna().any() else 0)
            X_parts.append(s_enc.values.reshape(-1, 1))
            discrete_mask.append(False)
        else:
            encoded = LabelEncoder().fit_transform(
                s.fillna("__missing__").astype(str)
            )
            X_parts.append(encoded.reshape(-1, 1))
            discrete_mask.append(True)
        col_names_used.append(c)

    if not X_parts:
        return {"success": False, "error": "No feature columns found."}

    X = np.hstack(X_parts)

    if target_is_numeric:
        mi_scores = mutual_info_regression(X, y, discrete_features=discrete_mask, random_state=42)
    else:
        mi_scores = mutual_info_classif(X, y, discrete_features=discrete_mask, random_state=42)

    # ── Rank results ──────────────────────────────────────────────────────────
    results = []
    for i, c in enumerate(col_names_used):
        results.append({
            "feature": c,
            "mutual_info_score": round(float(mi_scores[i]), 4),
            "pearson_correlation": pearson.get(c),
            "p_value": p_values.get(c),
            "significant": bool(
                p_values.get(c, 1.0) < 0.05 if c in p_values else mi_scores[i] > 0.01
            ),
        })

    results.sort(key=lambda x: x["mutual_info_score"], reverse=True)
    top = results[:top_n]

    return {
        "success": True,
        "table": table,
        "target": target_col,
        "target_type": "numeric" if target_is_numeric else "categorical",
        "total_rows": row_count,
        "sample_rows_used": n_sample,
        "total_features_evaluated": len(results),
        "top_features": top,
        "recommended": [r["feature"] for r in top if r["significant"]][:5],
    }
